import Foundation
import Synchronization

/// **The neutral graph**: a program of a published module as the reader traced it (`tools/reader`, outside this
/// package), for every size of its task, read from its bytes. Nothing in it names Core AI, a unit or an arithmetic: the
/// operations are PyTorch's canonical ones (ATen) in the order they run, each output with its type, its shape and the
/// axes that hold rows; the types are the module's, computing in the format its weights are published in; each weight
/// named as the published file names it, with the operations that read it (its uses); a value computed from no input nor
/// weight a constant, its bytes given. Every shape or argument a size decides is an expression of the sizes
/// (`SizeExpression`).
///
/// **Variants**: what the module assumed of the sizes when traced (a branch, a padding to a multiple) are conditions;
/// sizes that break them are another variant, traced apart. A variant holds where one of its sets of conditions holds
/// (`when`, alternatives of conjunctions). **Classes**: the repeated children of a module list that compute the same
/// thing (a stack of layers) are one graph each (`classes`), written once, its weights `<list>.{i}.<rest>`, and each
/// child a node `call` of it (`graph`, `index`). **Names**: where a published file names its weights otherwise than the
/// traced code (a projection fused with its neighbours), the rules that find each one, data the engine applies.
///
/// The engine refuses a schema it does not know.
public struct NeutralGraph: Sendable {
    public static let schema = 1

    public let name: String
    /// The element the weights are published in (`bfloat16`, `float32`…), PyTorch's name.
    public let published: String
    public let sizes: [String: Size]
    /// **Each input's role** in the task that runs the program, by the input's name: words of the task, not the engine's,
    /// which it reads to know what its client gives at each run or once (`Program.once`); none, a graph that says none.
    public let roles: [String: String]
    public internal(set) var variants: [Variant]
    public let names: [Rename]

    /// A size of the task: whether it sets rows (an axis that depends on it holds rows), and its domain (Python's
    /// `range(start, stop, step)`).
    public struct Size: Sendable, Equatable {
        public let rows: Bool
        public let domain: StrideTo<Int>
        public static func == (a: Size, b: Size) -> Bool { a.rows == b.rows && Array(a.domain) == Array(b.domain) }
    }

    /// A rule that finds a traced weight in a published file: a name matching `match` (a regular expression) is
    /// `source` there (`$1`… its groups), or its part `part` of `of` along the rows of a fused tensor.
    public struct Rename: Sendable, Equatable {
        public let match: String, source: String
        public let part: Int?, of: Int?
        /// The name another tool's file gives the same tensor (a quantizer's that renamed it), its captures as `source`'s.
        public var also: String? = nil

        /// `match`, whole: compiled once a process, a graph's rules each tried on every weight it has.
        var expression: NSRegularExpression? {
            if let known = Self.compiled.withLock({ $0[match] }) { return known }
            guard let e = try? NSRegularExpression(pattern: "^" + match + "$") else { return nil }
            Self.compiled.withLock { $0[match] = e }
            return e
        }
        private static let compiled = Mutex<[String: NSRegularExpression]>([:])
    }

    public struct Variant: Sendable {
        /// Alternatives, each a conjunction of conditions on the sizes.
        public let when: [[SizeExpression]]
        public let inputs: [Tensor]
        public let weights: [Weight]
        public let constants: [Constant]
        public let nodes: [Node]
        public let outputs: [(name: String, value: Argument)]
        public let classes: [String: Graph]

        /// Whether it holds at `sizes`: one of its sets of conditions all true.
        public func holds(_ sizes: [String: Int]) throws -> Bool {
            try when.contains { try $0.allSatisfy { try $0.holds(sizes) } }
        }
    }

    /// A class's graph: its inputs (`in0`, `in1`… by first use), its operations, its outputs (`out0`… in order).
    public struct Graph: Sendable {
        public let inputs: [Tensor]
        public let nodes: [Node]
        public let outputs: [Argument]
        /// **A class of two ranges of rows** (`joined`): what the second range reads in place of the first's weights and
        /// values without rows, by the first's names; and the first range's rows. Of one, none.
        public internal(set) var beyond: [String: String] = [:]
        public internal(set) var first: Dimension? = nil
    }

    /// A dimension: fixed, or an expression of the sizes.
    public enum Dimension: Sendable, Equatable {
        case fixed(Int), size(SizeExpression)
        public func value(_ sizes: [String: Int]) throws -> Int {
            switch self {
            case .fixed(let n): n
            case .size(let e): try e.int(sizes)
            }
        }
    }

    /// A tensor's type: its element (PyTorch's name), its shape, the axes that hold rows.
    public struct Tensor: Sendable, Equatable {
        public let name: String
        public let element: String
        public let shape: [Dimension]
        public let rows: [Int]
        public func shape(_ sizes: [String: Int]) throws -> [Int] { try shape.map { try $0.value(sizes) } }
    }

    /// A weight: its type and where it is read (each operation past its re-layings, and the operand it is).
    public struct Weight: Sendable, Equatable {
        public let tensor: Tensor
        public let uses: [Use]
        public struct Use: Sendable, Equatable { public let op: String, operand: Int? }
        public var name: String { tensor.name }
    }

    /// A constant: its element, its shape, its bytes as they lie.
    public struct Constant: Sendable, Equatable {
        public let name: String, element: String
        public let shape: [Int]
        public let bytes: Data
    }

    /// An operation: its name (`linear.default`, `call`), its arguments, its results (a tensor's type, a size, or none).
    /// A `call` names the class it runs and the child's index.
    public struct Node: Sendable, Equatable {
        public let name: String, op: String
        public let args: [Argument]
        public let kwargs: [String: Argument]
        public let results: [Result?]
        public let graph: String?, index: Int?

        /// The values its arguments name, in order, its keywords' after by their names.
        var operands: [String] { args.flatMap(\.operands) + kwargs.keys.sorted().flatMap { kwargs[$0]!.operands } }
    }

    public enum Result: Sendable, Equatable {
        case tensor(Tensor)
        case size(SizeExpression)
    }

    /// An operation's argument: a value of the graph by its name, an expression of the sizes, a list, a literal, an
    /// element (`dtype`), or another of PyTorch's kinds (a memory format, a layout) by its kind and its value as written.
    public indirect enum Argument: Sendable, Equatable {
        case value(String), size(SizeExpression), list([Argument])
        case int(Int), float(Double), bool(Bool), string(String), none
        case element(String), other(String, String)

        /// The value it names, if it names one.
        public var named: String? { if case .value(let v) = self { v } else { nil } }

        /// The values it names, a list's in its order.
        var operands: [String] {
            switch self {
            case .value(let v): [v]
            case .list(let xs): xs.flatMap(\.operands)
            default: []
            }
        }

        /// An integer: a literal, or a size expression at `sizes`. Nil where it is neither; thrown where the expression
        /// is a float.
        func int(_ sizes: [String: Int]) throws -> Int? {
            switch self {
            case .int(let i): i
            case .size(let e): try e.int(sizes)
            default: nil
            }
        }

        /// A number: a literal (a boolean as 0 or 1), or a size expression at `sizes`, a float where it divides
        /// (`(height − 1) / 2`). Nil where it is neither.
        func number(_ sizes: [String: Int]) throws -> Double? {
            switch self {
            case .int(let i): Double(i)
            case .float(let x): x
            case .bool(let b): b ? 1 : 0
            case .size(let e): try e.value(sizes).double
            default: nil
            }
        }

        /// A list of integers (`int`). Nil where it is no list or one of its elements no integer.
        func ints(_ sizes: [String: Int]) throws -> [Int]? {
            guard case .list(let xs) = self else { return nil }
            var r: [Int] = []
            for x in xs { guard let i = try x.int(sizes) else { return nil }; r.append(i) }
            return r
        }
    }

    // MARK: - Reading

    /// **The graph of `bytes`**: its schema known, every expression parsed.
    public init(_ bytes: Data) throws {
        guard let j = try JSONSerialization.jsonObject(with: bytes) as? [String: Any] else { throw Failure("a neutral graph: no object") }
        let r = Reader()
        guard let schema = j["schema"] as? Int, schema == Self.schema else { throw Failure("a neutral graph of schema \(j["schema"] ?? "none"), not \(Self.schema)") }
        name = try r.string(j["name"], "name")
        published = try r.string(j["published"], "published")
        var sizes: [String: Size] = [:]
        for (s, v) in try r.object(j["sizes"], "sizes") {
            let o = try r.object(v, "size \(s)"), d = try r.array(o["domain"], "size \(s)'s domain").map { try r.int($0, "size \(s)'s domain") }
            guard d.count == 3, d[2] > 0 else { throw Failure("size \(s): a domain \(d)") }
            sizes[s] = Size(rows: o["rows"] as? Bool ?? false, domain: stride(from: d[0], to: d[1], by: d[2]))
        }
        self.sizes = sizes
        roles = try (j["roles"].map { try r.object($0, "roles") } ?? [:]).mapValues { try r.string($0, "a role") }
        names = try r.array(j["names"] ?? [Any](), "names").map { a in
            let o = try r.object(a, "a name's rule")
            let match = try r.string(o["match"], "match")
            // Read later, a rule that is no expression would match nothing, and its weights be missed by their names.
            guard (try? NSRegularExpression(pattern: "^" + match + "$")) != nil else { throw Failure("a name's rule is no expression: \(match)") }
            return Rename(match: match, source: try r.string(o["source"], "source"),
                          part: o["part"] as? Int, of: o["of"] as? Int, also: try o["also"].map { try r.string($0, "also") })
        }
        variants = try r.array(j["variants"], "variants").map { try r.variant($0) }
        guard !variants.isEmpty else { throw Failure("\(name): no variant") }
    }

    /// **The variant at `sizes`**: each size given and within its domain, the first variant that holds.
    public func variant(_ sizes: [String: Int]) throws -> Variant {
        for (s, size) in self.sizes {
            guard let v = sizes[s] else { throw Failure("\(name): no size \(s)") }
            guard size.domain.contains(v) else { throw Failure("\(name): \(s) = \(v) outside its domain") }
        }
        guard let v = try variants.first(where: { try $0.holds(sizes) }) else { throw Failure("\(name): no variant holds at \(sizes)") }
        return v
    }

    /// **The sizes a declaration is read at**, each of `paliers` at its palier p: at p where the variant holding there
    /// holds at p − 1 too (the graph pads nothing below p: its shapes at p hold every size up to it), at p − 1 otherwise
    /// (the graph pads below p: the variant that holds below it, its padding reaching p). Refused where a class's rows read
    /// so fall short of those at p.
    public func paliered(_ sizes: [String: Int], paliers: [String: Int]) throws -> [String: Int] {
        var at = sizes
        for (s, p) in paliers.sorted(by: { $0.key < $1.key }) {
            var top = at, below = at
            (top[s], below[s]) = (p, p - 1)
            let v = try variant(top)
            guard try !v.holds(below) else { at[s] = p; continue }
            let w = try variant(below)
            for (c, g) in v.classes {
                for (k, i) in g.inputs.enumerated() where !i.rows.isEmpty {
                    guard let j = w.classes[c]?.inputs[k], !j.rows.isEmpty else { continue }
                    let (want, have) = (try i.shape(top)[i.rows[0]], try j.shape(below)[j.rows[0]])
                    guard have >= want else { throw Failure("\(name): \(c)'s rows at \(s) = \(p - 1), \(have), short of \(want) at its palier") }
                }
            }
            at[s] = p - 1
        }
        return at
    }

    /// The JSON's pieces, each refused by name where it is not what the schema says.
    struct Reader {
        func object(_ a: Any?, _ what: String) throws -> [String: Any] {
            guard let o = a as? [String: Any] else { throw Failure("\(what): no object") }
            return o
        }
        func array(_ a: Any?, _ what: String) throws -> [Any] {
            guard let o = a as? [Any] else { throw Failure("\(what): no list") }
            return o
        }
        func string(_ a: Any?, _ what: String) throws -> String {
            guard let s = a as? String else { throw Failure("\(what): no string") }
            return s
        }
        func int(_ a: Any?, _ what: String) throws -> Int {
            guard let n = a as? NSNumber, !isBool(n), !CFNumberIsFloatType(n) else { throw Failure("\(what): no integer") }
            return n.intValue
        }
        func isBool(_ n: NSNumber) -> Bool { n === kCFBooleanTrue || n === kCFBooleanFalse }

        func variant(_ a: Any) throws -> Variant {
            let o = try object(a, "a variant")
            let when = try array(o["when"], "when").map { try array($0, "a set of conditions").map { try SizeExpression(try string($0, "a condition")) } }
            let weights = try array(o["weights"], "weights").map { w in
                let t = try tensor(w, "a weight")
                let uses = try array(try object(w, "a weight")["uses"] ?? [Any](), "\(t.name)'s uses").map { u in
                    let p = try array(u, "\(t.name)'s use")
                    return Weight.Use(op: try string(p.first, "\(t.name)'s use"), operand: p.count > 1 ? p[1] as? Int : nil)
                }
                return Weight(tensor: t, uses: uses)
            }
            let constants = try array(o["constants"] ?? [Any](), "constants").map { c in
                let k = try object(c, "a constant"), n = try string(k["name"], "a constant's name")
                guard let bytes = Data(base64Encoded: try string(k["data"], "\(n)'s data")) else { throw Failure("\(n): its data not base64") }
                return Constant(name: n, element: try string(k["dtype"], "\(n)'s dtype"),
                                shape: try array(k["shape"], "\(n)'s shape").map { try int($0, "\(n)'s shape") }, bytes: bytes)
            }
            let outputs = try array(o["outputs"], "outputs").map { x in
                let k = try object(x, "an output")
                var rest = k
                rest["name"] = nil
                return (name: try string(k["name"], "an output's name"), value: try argument(rest))
            }
            var classes: [String: Graph] = [:]
            for (n, g) in try object(o["classes"] ?? [String: Any](), "classes") {
                let k = try object(g, "class \(n)")
                classes[n] = Graph(inputs: try array(k["inputs"], "\(n)'s inputs").map { try tensor($0, "an input of \(n)") },
                                   nodes: try array(k["nodes"], "\(n)'s operations").map { try node($0) },
                                   outputs: try array(k["outputs"], "\(n)'s outputs").map { try argument($0) })
            }
            return Variant(when: when, inputs: try array(o["inputs"], "inputs").map { try tensor($0, "an input") }, weights: weights,
                           constants: constants, nodes: try array(o["nodes"], "operations").map { try node($0) }, outputs: outputs, classes: classes)
        }

        func dimension(_ a: Any, _ what: String) throws -> Dimension {
            if let s = a as? String { return .size(try SizeExpression(s)) }
            return .fixed(try int(a, what))
        }

        func tensor(_ a: Any, _ what: String) throws -> Tensor {
            let o = try object(a, what), n = o["name"] as? String ?? ""
            return Tensor(name: n, element: try string(o["dtype"], "\(what) \(n)'s dtype"),
                          shape: try array(o["shape"], "\(what) \(n)'s shape").map { try dimension($0, "\(what) \(n)'s shape") },
                          rows: try array(o["rows"] ?? [Any](), "\(what) \(n)'s rows").map { try int($0, "\(what) \(n)'s rows") })
        }

        func node(_ a: Any) throws -> Node {
            let o = try object(a, "an operation"), n = try string(o["name"], "an operation's name")
            let results: [Result?] = try array(o["out"] ?? [Any](), "\(n)'s results").map { r in
                if r is NSNull { return nil }
                let k = try object(r, "\(n)'s result")
                if let s = k["size"] { return .size(try SizeExpression(try string(s, "\(n)'s size"))) }
                return .tensor(try tensor(r, "\(n)'s result"))
            }
            var kwargs: [String: Argument] = [:]
            for (k, v) in try object(o["kwargs"] ?? [String: Any](), "\(n)'s keywords") { kwargs[k] = try argument(v) }
            return Node(name: n, op: try string(o["op"], "\(n)'s op"), args: try array(o["args"] ?? [Any](), "\(n)'s arguments").map { try argument($0) },
                        kwargs: kwargs, results: results, graph: o["graph"] as? String, index: o["index"] as? Int)
        }

        func argument(_ a: Any) throws -> Argument {
            switch a {
            case is NSNull: return .none
            case let s as String: return .string(s)
            case let n as NSNumber:
                if isBool(n) { return .bool(n.boolValue) }
                return CFNumberIsFloatType(n) ? .float(n.doubleValue) : .int(n.intValue)
            case let xs as [Any]: return .list(try xs.map { try argument($0) })
            case let o as [String: Any]:
                guard o.count == 1, let (k, v) = o.first else { throw Failure("an argument of keys \(o.keys.sorted())") }
                switch k {
                case "v": return .value(try string(v, "a value's name"))
                case "e": return .size(try SizeExpression(try string(v, "an expression")))
                case "dtype": return .element(try string(v, "a dtype"))
                case "float":
                    let s = try string(v, "a float")
                    guard let d = Double(s.replacingOccurrences(of: "inf", with: "infinity")) else { throw Failure("a float \(s)") }
                    return .float(d)
                default: return .other(k, "\(v)")
                }
            default: throw Failure("an argument \(a)")
            }
        }
    }
}
