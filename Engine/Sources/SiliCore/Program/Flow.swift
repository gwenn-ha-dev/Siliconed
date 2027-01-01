import CoreAI
import Foundation

/// **A step written once, emitted in the arithmetic of the rows it computes.** A client writes its step as operations
/// of sense on values — a norm, a product, the stream's update, an activation, an attention — read from and written to
/// named arguments; the engine emits each operation in one of two arithmetics, which the client never names:
///
///     plain     each op as written, in the element of the file's format (bf16: a file in bf16, or the
///               activations beside a file's int8 codes; f32: a network whose reference computes in f32), f32 where the client
///               widens it: the GPU's rows of a model's own arithmetic. `rounded()` and `wide()` are the client's word
///               on where a value comes back to that element or leaves it.
///     guarded   f16 under the guard (`Guard.swift`, `Neural.swift`): a value travels as (unit, factors), each factor a
///               power of two a row, never multiplied while no op reads the true value; every product's input brought
///               under its target, the stream held in [2¹³, 2¹⁴] by its own update rule, a gate held as (ĝ, G) computed in
///               the graph. The ANE's rows (`neural`: its products q64 on its copy of the codes), and a file's codes on
///               both units. `rounded()` and `wide()` say nothing here: f16 is the element.
///
/// **The arguments are made as they are read**, at the shape the declaration gives (`Context`): a per-row tensor at the
/// call's rows (its factor beside it where it is declared with one, guarded), a weight at its layout, a tensor at the shape
/// the client gives. A body is run twice: once to learn its arguments, once to write the module over them — it must
/// compute the same graph both times (it is a function of the flow alone).
extension Aicode {
    public final class Flow {
        /// The arithmetic an op is emitted in.
        public enum Emission: Hashable, Sendable {
            /// The file's format, its floats in `element`.
            case plain(Aicode.Element)
            case guarded(neural: Bool)
            public var isGuarded: Bool { if case .guarded = self { true } else { false } }
            /// The ANE's function: its products on its copy of the codes (`Aicode.Block.q64`).
            public var neural: Bool { self == .guarded(neural: true) }
        }

        /// **A value of the step**. Plain: `unit` is the value. Guarded: its true value is `unit` times each of `factors`
        /// (powers of two in f16, `[1, rows, 1]` a row's or `[1, 1, 1]` the tensor's), none a true value; `bounded`, a true
        /// value whose size the activations do not decide (a norm's output, a `tanh`): what the stream's update may add
        /// as it is. `under`: a kept value's unit under 2^under by construction (a SwiGLU's, `gatedSiLU16`), what a
        /// product reads without ranging it first. `top`: a bound of its true value's size known without reading it (f32
        /// `[1, 1, 1, 1]`: a norm's 1, times a constant, times a gain's largest, through SiLU), what a convolution brings
        /// its window under by, no reduction over its values that would hold the values apart from the kernels around it.
        public struct Value {
            public let unit: Int
            public let factors: [Int]
            public let bounded: Bool
            public let under: Int?
            public let top: Int?
            public init(_ unit: Int, factors: [Int] = [], bounded: Bool = false, under: Int? = nil, top: Int? = nil) {
                self.unit = unit; self.factors = factors; self.bounded = bounded; self.under = under; self.top = top
            }
            /// The same value, its bound `top`.
            public func bounded(by top: Int?) -> Value { Value(unit, factors: factors, bounded: bounded, under: under, top: top) }
            public var isTrue: Bool { factors.isEmpty }
        }

        /// What an argument is, as the declaration says it (`Context`): rows of a per-row tensor (`count`, all its rows,
        /// read where the step reads it whole; `factor`, its factor's argument where it is declared with one), a weight
        /// placed, a tensor of `bytes`, which its
        /// client writes in the flow's element.
        public enum Argument: Sendable, Equatable {
            case rows(width: Int, element: Aicode.Element, count: Int, whole: Bool, factor: String?)
            case weight(shape: [Int], element: Aicode.Element)
            /// `lies`: the element a GPU beside the ANE in another format wrote it in (`Block.Declaration.beside`), read
            /// by the ANE as its bytes (`Aicode.Block.rebuilt16`); nil, the emission's.
            case tensor(bytes: Int, lies: Aicode.Element? = nil)
            /// **A band's function's window and output** (`Bands.Geometry`): their bands, halo, factors, mask and validity by
            /// the names `Bands` gives them (`window`, `write`).
            case window(Bands.Geometry.Window)
            case output(Bands.Geometry.Output)
            /// A convolution's kernel `[O, C, kh, kw]` (`full`), given at `given` (`Bands.flat`: the shape Core AI reads
            /// without a copy), in `element`.
            case kernel(full: [Int], given: [Int], element: Aicode.Element)
        }

        /// **How a step uses an argument**, as it asks after it: rows or a tensor read, or written (`kept`: a value under
        /// its factors, guarded); a weight a product reads (`biased`: with the bias of that name, in the plain emission;
        /// `wide`: of an f32 input, in the plain emission, where the model computes in f32), or one read as it is placed (a
        /// gain, a bias), or a bias laid inside its product's weight (`joined`). What the engine tells the weights' recipes
        /// and the per-row tensors' factors by (`Block.flowing`).
        public enum Use: Sendable, Equatable {
            case read, written(kept: Bool), product, biased(String), wide, weight, joined
            public var input: Bool { if case .written = self { false } else { true } }
        }

        /// **What the engine tells a flow of its arguments** by their names and their use: nil for a name the declaration
        /// does not hold.
        public struct Context: @unchecked Sendable {
            public let argument: @Sendable (_ name: String, _ use: Use) -> Argument?
            /// **A per-row tensor's rows the ANE holds**, in a GPU's function beside it in another format (`Beside`): nil,
            /// none, or a function the ANE does not share.
            public let beside: @Sendable (_ name: String) -> Beside?
            public init(_ argument: @escaping @Sendable (String, Use) -> Argument?,
                        beside: @escaping @Sendable (String) -> Beside? = { _ in nil }) {
                self.argument = argument; self.beside = beside
            }
            /// A table, for a step built by hand (a test's).
            public static func table(_ t: [String: Argument]) -> Context { Context { name, _ in t[name] } }
        }

        /// **The ANE's rows of a per-row tensor, in a GPU's function beside it** (`Block.Build.Beside`): its first `rows` of
        /// the call (`whole`, of all its rows where the step reads it whole) in f16 under the guard — under their factor
        /// where `factored`, its true value else —, the rest in the plain emission's element. Read and written as
        /// `<name>@ane` and `<name>@ane.factor` beside `<name>`, its other rows: names the engine binds by `<name>`'s.
        public struct Beside: Sendable, Equatable {
            public let rows: Int, whole: Int
            public let factored: Bool
            public init(rows: Int, whole: Int, factored: Bool) { (self.rows, self.whole, self.factored) = (rows, whole, factored) }
            static let mark = "@ane"
            /// The name of the ANE's rows of `name`, and of their factor.
            public static func neural(_ name: String) -> String { name + mark }
            public static func factor(_ name: String) -> String { name + mark + ".factor" }
            /// The name an argument of the ANE's rows is so named after, and whether it is their factor; nil, none.
            public static func base(_ name: String) -> (name: String, factor: Bool)? {
                if name.hasSuffix(mark) { return (String(name.dropLast(mark.count)), false) }
                if name.hasSuffix(mark + ".factor") { return (String(name.dropLast(mark.count + 7)), true) }
                return nil
            }
        }

        public let emission: Emission
        /// The call's rows.
        public let rows: Int
        /// A tapped run's function: `tap` writes (in a fused function, the step's own: `Part.tapped`).
        public private(set) var tapped: Bool
        /// The step's context (in a fused function, the step's own: `Part.context`).
        private(set) var context: Context
        /// **In a fused function** (`fused`), how the step under way meets each of its names (`Part.names`); the values its
        /// steps wrote that a later one reads, by what they are in every call (`Name.identity`).
        private var names: [String: Name]?
        private var passed: [String: Int] = [:]
        public private(set) var module: Module
        /// The graph, for what the vocabulary does not say (an op of one client's alone): its values are `Value.unit`s.
        public var block: Aicode.Block { module.body }
        var constants = ScalingConstants()
        /// The first run's arguments, in the order they are read; nil once they are the module's.
        private var recording: [(String, Entry)]?
        private var read: [String: Int] = [:]
        private var written: [String: Int] = [:]
        private var outputs: [(String, Int)] = []

        init(rows: Int, emission: Emission, tapped: Bool, context: Context, arguments: [(String, Entry)]?) {
            (self.rows, self.emission, self.tapped, self.context) = (rows, emission, tapped, context)
            module = Module(arguments: arguments ?? [])
            recording = arguments == nil ? [] : nil
        }

        /// **The module of `body`** at `rows` in `emission`: the body run once for its arguments, once over them.
        public static func module(rows: Int, emission: Emission, tapped: Bool = false, context: Context,
                                  _ body: (Flow) throws -> Void) rethrows -> Module {
            let probe = Flow(rows: rows, emission: emission, tapped: tapped, context: context, arguments: nil)
            try body(probe)
            let flow = Flow(rows: rows, emission: emission, tapped: tapped, context: context, arguments: probe.recording!)
            try body(flow)
            flow.module.outputs = flow.outputs.map { (name: $0.0, value: $0.1) }
            return flow.module
        }

        // MARK: - Arguments

        /// The argument `name` of `type`: made at its first read (the first run), the module's after. In a fused function,
        /// a value an earlier step wrote is passed as it was written (`passed`), the rest read by its argument's name.
        func argument(_ local: String, _ type: Entry) -> Int {
            var name = local
            if let names {
                if let (base, factor) = Beside.base(local), names[local] == nil, let a = names[base]?.argument {
                    // The ANE's rows of a name the function reads beside it (`Beside`): its argument's, so named.
                    name = factor ? Beside.factor(a) : Beside.neural(a)
                } else {
                    guard let n = names[local] else { preconditionFailure("\(local): not met when its step was read alone") }
                    if let id = n.identity, let v = passed[id] { return conformed(v, to: type, local) }
                    precondition(n.argument != nil, "\(local): passed within, never written before it is read")
                    name = n.argument!
                }
            }
            if let v = read[name] {
                precondition(block.types[v] == type, "\(name): read as \(Aicode.shape(type)), first as \(Aicode.shape(block.types[v]))")
                return v
            }
            let v: Int
            if recording != nil {
                recording!.append((name, type))
                v = block.add(Op("flow.argument", results: [type]))[0]
            } else {
                v = module.argument(name)
                precondition(block.types[v] == type, "\(name): not the argument the first run read")
            }
            read[name] = v
            return v
        }

        func declared(_ name: String, _ use: Use) -> Argument {
            guard let a = context.argument(name, use) else { preconditionFailure("\(name): nothing the declaration holds") }
            return a
        }

        /// The element of a per-row tensor or a weight, as a function reads it.
        static func scalarElement(_ t: NDArray.ScalarType) -> Aicode.Element {
            switch t {
            case .float32: .f32
            case .float16: .f16
            case .bfloat16: .bf16
            case .int8: .si8
            case .int32: .si32
            default: preconditionFailure("no element for \(t)")
            }
        }

        /// The element the emission's values travel in: f16 guarded; plain, the file's format's.
        public var element: Aicode.Element {
            switch emission {
            case .plain(let e): e
            case .guarded: .f16
            }
        }

        // MARK: - Factors

        /// **A factor, a value a row, lies on `factorColumns` columns**, each its value: 64 bytes a row, the ANE's unit of 512
        /// rows then a whole number of pages. A value a row packed, the rows past the ANE's began inside a page: Core AI copies
        /// such an argument on the CPU outside the stream's order, so that its call waited for every call before it, then was
        /// encoded with the GPU idle (on the M1 Pro, 5 s of the 38 of a transformer's eight steps).
        static let factorColumns = 32
        /// The factor argument `name` of `n` rows, `[1, n, 1]` in f16.
        private func factor(_ name: String, rows n: Int, _ element: Aicode.Element = .f16) -> Int {
            let wide = argument(name, Aicode.tensor([1, n, Self.factorColumns], element))
            return castUnlessSame(block.slice(wide, axis: 2, start: 0, size: 1), to: .f16)
        }
        /// The factors written so far as they lie: two products under one factor write one value (`output`).
        private var lying: [Int: Int] = [:]
        private func laid(_ f: Int) -> Int {
            if let l = lying[f] { return l }
            let l = Self.laid(f, in: block)
            lying[f] = l
            return l
        }
        /// Factor `f`, `[1, n, 1]`, as it lies.
        static func laid(_ f: Int, in b: Aicode.Block) -> Int { b.repeated(f, columns: factorColumns) }

        // MARK: - Reading

        /// **Per-row tensor `name`'s rows of this call** (all its rows where the step reads it whole), `[1, rows, width]`
        /// unless `shape` (the same elements) says otherwise. Guarded, a tensor declared with a factor comes with it, at
        /// `[1, rows, 1]`.
        public func rows(_ name: String, shape: [Int]? = nil) -> Value {
            guard case .rows(let width, let element, let count, let whole, let factor) = declared(name, .read) else {
                preconditionFailure("\(name): no per-row tensor")
            }
            let n = whole ? count : rows
            let s = shape ?? [1, n, width]
            precondition(s.reduce(1, *) == n * width, "\(name): \(s) for \(n) rows of \(width)")
            if let b = context.beside(name), (whole ? b.whole : b.rows) > 0, !isPassed(name) {
                return Value(besideRows(name, b, rows: n, ane: whole ? b.whole : b.rows, width: width, element: element, shape: s))
            }
            let u = argument(name, Aicode.tensor(s, element))
            guard let factor else { return Value(u) }
            precondition(emission.isGuarded, "\(name): a factor in the plain emission")
            precondition(shape == nil, "\(name): its factor reads its rows as they lie")
            guard case .rows(Self.factorColumns, let fe, _, _, _) = declared(factor, .read) else { preconditionFailure("\(factor): no factor") }
            return Value(u, factors: [self.factor(factor, rows: n, fe)])
        }

        /// A name a fused function passes within: read as it was written, whatever the ANE holds.
        private func isPassed(_ local: String) -> Bool {
            guard let names, let id = names[local]?.identity else { return false }
            return passed[id] != nil
        }

        /// **Rows read beside the ANE** (`Beside`): its `ane` first rows in f16, times their factor where they have one, in
        /// f32, then in `element`; the GPU's after them in `element`; one value of `n` rows at `shape`, a true value.
        private func besideRows(_ name: String, _ b: Beside, rows n: Int, ane: Int, width: Int, element: Aicode.Element, shape: [Int]) -> Int {
            precondition(!emission.isGuarded, "\(name): the ANE's rows beside a GPU under the guard, its own format")
            var t = castUnlessSame(argument(Beside.neural(name), Aicode.tensor([1, ane, width], .f16)), to: .f32)
            if b.factored {
                t = block.binary(.mul, t, castUnlessSame(factor(Beside.factor(name), rows: ane), to: .f32))
            }
            t = castUnlessSame(t, to: element)
            if n > ane { t = block.concat([t, argument(name, Aicode.tensor([1, n - ane, width], element))], axis: 1) }
            return Aicode.shape(block.types[t]).shape == shape ? t : block.reshape(t, shape)
        }

        /// **Tensor `name`** at `shape`, in `element` (the emission's unless told: `element`). `bounded`: a true value bounded by construction, which
        /// the client knows and the flow cannot see (a `tanh` an edge computed): what the stream's update multiplies as it is.
        public func tensor(_ name: String, _ shape: [Int], _ element: Aicode.Element? = nil, bounded: Bool = false) -> Value {
            guard case .tensor(let bytes, let lies) = declared(name, .read) else { preconditionFailure("\(name): no tensor") }
            if let lies {
                // Written by a plain GPU (its element, as it reads it), read by the ANE in f16.
                let written = element ?? lies
                precondition(written.bytes(shape.reduce(1, *)) <= bytes, "\(name): \(shape) past its \(bytes) bytes")
                switch written {
                case .f16: return Value(argument(name, Aicode.tensor(shape, .f16)), bounded: bounded)
                case .bf16:
                    let raw = argument(name, Aicode.tensor(Array(shape.dropLast()) + [2 * shape.last!], .si8))
                    return Value(block.rebuilt16(raw), bounded: bounded)
                default: preconditionFailure("\(name): written in \(written), which the ANE reads not")
                }
            }
            let e = element ?? self.element
            precondition(e.bytes(shape.reduce(1, *)) <= bytes, "\(name): \(shape) past its \(bytes) bytes")
            return Value(argument(name, Aicode.tensor(shape, e)), bounded: bounded)
        }

        /// **Weight `name` as it is placed** (a gain, a bias): its layout's shape and element.
        public func weight(_ name: String) -> Value {
            guard case .weight(let shape, let element) = declared(name, .weight) else { preconditionFailure("\(name): no weight") }
            return Value(argument(name, Aicode.tensor(shape, element)))
        }

        /// Weight `name`'s layout, as `use` reads it: a product's, or one read as it is placed (a gain read `[1, 1, n]`).
        func weightArgument(_ name: String, _ use: Use = .product) -> (shape: [Int], element: Aicode.Element) {
            guard case .weight(let shape, let element) = declared(name, use) else { preconditionFailure("\(name): no weight") }
            return (shape, element)
        }

        // MARK: - Writing

        /// **`v` written to `name`**: rows of a per-row tensor in its element — guarded, with its factor where the tensor is
        /// declared with one (the unit, the factors' product; a true value brought under 2¹⁴ first), its true value
        /// otherwise —, or a tensor: its true value in the flow's element (`as`: the element the loop reads it in, an
        /// output of the block's own, f32).
        public func write(_ name: String, _ v: Value, as tensorElement: Aicode.Element? = nil) {
            switch declared(name, .written(kept: !v.isTrue)) {
            case .rows(let width, let element, _, _, let factor):
                precondition(tensorElement == nil, "\(name): rows written in their own element, not as \(tensorElement!)")
                if let b = context.beside(name), b.rows > 0 {
                    writeBeside(name, real(v).unit, b, width: width, element: element)
                    return
                }
                guard let factor else {
                    let u = castUnlessSame(real(v).unit, to: element)
                    output(name, u)
                    return
                }
                precondition(emission.isGuarded, "\(name): a factor in the plain emission")
                let kept: (unit: Int, factor: Int) = v.isTrue ? block.ranged16(castUnlessSame(v.unit, to: .f16), under: 14) : (v.unit, folded(v.factors))
                let (u, f) = kept
                guard case .rows(Self.factorColumns, let fe, _, _, _) = declared(factor, .written(kept: false)) else { preconditionFailure("\(factor): no factor") }
                let (cu, cf) = (castUnlessSame(u, to: element), castUnlessSame(f, to: fe))
                output(name, cu)
                output(factor, laid(cf))
            case .tensor:
                output(name, castUnlessSame(real(v).unit, to: tensorElement ?? element))
            case .output(let o):
                precondition(tensorElement == nil, "\(name): a plane written in its own element, not as \(tensorElement!)")
                for (n, u) in plane(name, v, o) { output(n, u) }
            case .weight, .kernel, .window:
                preconditionFailure("\(name): a weight or a window written")
            }
        }

        /// **Rows written beside the ANE** (`Beside`): its first rows brought under 2¹⁴ in f16 with their factor where the
        /// tensor has one (its true value in f16 otherwise), the GPU's in `element`. A fused function passes the whole value.
        /// What a GPU step writes for the ANE is f16's: an attention's output, a product of a norm's; the stream, which
        /// passes 65 504, the engine converts itself (`Block.convert`).
        private func writeBeside(_ name: String, _ u: Int, _ b: Beside, width: Int, element: Aicode.Element) {
            precondition(!emission.isGuarded, "\(name): the ANE's rows beside a GPU under the guard, its own format")
            let all = Aicode.shape(block.types[u]).shape, n = all.reduce(1, *) / width
            let flat = all == [1, n, width] ? u : block.reshape(u, [1, n, width])
            let ane = block.slice(flat, axis: 1, start: 0, size: b.rows)
            if b.factored {
                let (unit, factor) = block.ranged16(castUnlessSame(ane, to: .f16), under: 14)
                output(Beside.neural(name), castUnlessSame(unit, to: .f16))
                output(Beside.factor(name), laid(castUnlessSame(factor, to: .f16)))
            } else {
                output(Beside.neural(name), castUnlessSame(ane, to: .f16))
            }
            if n > b.rows { output(name, castUnlessSame(block.slice(flat, axis: 1, start: b.rows, size: n - b.rows), to: element)) }
            // Last: `output` passes what it writes, here the GPU's rows alone; a later step of the function reads the whole.
            if let names, let id = names[name]?.identity { passed[id] = u }
        }

        /// **What a check listens to** (`Block.Step.taps`): `v`'s true value into per-row tensor `name`, in its element —
        /// in a tapped run's function alone (the GPU's). A kept value's factors multiplied out in f32, then one rounding to
        /// the element: a value under several (a feed-forward's, F₂ F₂ g₁ g₃ g₄) leaves f16 partway through their product
        /// where its true value does not; each product by a power of two is exact in f32.
        public func tap(_ name: String, _ v: Value) {
            guard tapped else { return }
            guard case .rows(_, let element, _, _, _) = declared(name, .written(kept: false)) else { preconditionFailure("\(name): no per-row tensor") }
            let t = v.isTrue ? v.unit : real(Value(castUnlessSame(v.unit, to: .f32), factors: v.factors)).unit
            output(name, castUnlessSame(t, to: element))
        }

        /// An output once: the same value written twice under one name (a factor three products share) is written once. In
        /// a fused function, a value a later step reads is kept for it (`passed`), and written out only where a function
        /// outside reads it (`Name.argument`): the last step's that writes it, what the arena held after the steps apart.
        private func output(_ local: String, _ value: Int) {
            guard let names else {
                if let w = written[local] { precondition(w == value, "\(local): written twice, two values"); return }
                written[local] = value
                outputs.append((local, value))
                return
            }
            if let (base, factor) = Beside.base(local), names[local] == nil {
                guard let a = names[base]?.argument else { return }
                let name = factor ? Beside.factor(a) : Beside.neural(a)
                if let i = outputs.firstIndex(where: { $0.0 == name }) { outputs[i].1 = value } else { outputs.append((name, value)) }
                return
            }
            guard let n = names[local] else { preconditionFailure("\(local): not met when its step was read alone") }
            if let id = n.identity { passed[id] = value }
            guard let name = n.argument else { return }
            if let i = outputs.firstIndex(where: { $0.0 == name }) { outputs[i].1 = value } else { outputs.append((name, value)) }
        }

        /// A value passed within a fused function, read at `type`: the same elements, reshaped where the reader reads
        /// them otherwise (a row's heads apart, `[1, rows, heads, hd]`, read `[1, rows, d]`).
        private func conformed(_ v: Int, to type: Entry, _ local: String) -> Int {
            guard block.types[v] != type else { return v }
            let (have, want) = (Aicode.shape(block.types[v]), Aicode.shape(type))
            precondition(have.element == want.element && have.shape.reduce(1, *) == want.shape.reduce(1, *),
                         "\(local): passed as \(have), read as \(want)")
            return block.reshape(v, want.shape)
        }

        // MARK: - Fused

        /// **How a step of a fused function meets one of its names** (`Block.fusing`): `argument`, the function's argument
        /// or output it is read from or written to (nil, an output no function outside reads, or a read always passed);
        /// `identity`, what it is in every call of its form where a value is passed within (nil, never).
        public struct Name: Sendable, Equatable {
            public let argument: String?
            public let identity: String?
            public init(argument: String?, identity: String? = nil) { self.argument = argument; self.identity = identity }
        }

        /// A step of a fused function: its body over its own context, tapped or not, its names (`Name`).
        public struct Part {
            public let context: Context
            public let tapped: Bool
            public let names: [String: Name]
            public let body: (Flow) throws -> Void
            public init(context: Context, tapped: Bool, names: [String: Name], body: @escaping (Flow) throws -> Void) {
                self.context = context; self.tapped = tapped; self.names = names; self.body = body
            }
        }

        /// **One module of several steps' bodies** at `rows` in `emission`, run in order as one graph: what a step writes
        /// that a later one reads passed as a value, never through an argument (`Name`).
        public static func fused(rows: Int, emission: Emission, parts: [Part]) throws -> Module {
            precondition(!parts.isEmpty, "no step to fuse")
            func run(_ flow: Flow) throws {
                for p in parts {
                    (flow.context, flow.tapped, flow.names) = (p.context, p.tapped, p.names)
                    try p.body(flow)
                }
            }
            let probe = Flow(rows: rows, emission: emission, tapped: false, context: parts[0].context, arguments: nil)
            try run(probe)
            let flow = Flow(rows: rows, emission: emission, tapped: false, context: parts[0].context, arguments: probe.recording!)
            try run(flow)
            flow.module.outputs = flow.outputs.map { (name: $0.0, value: $0.1) }
            return flow.module
        }

        // MARK: - The guard's factors

        /// The product of powers of two `factors`: one as it is; several by their exponents summed (`exponent16`), so
        /// that no partial product leaves f16 where the whole does not.
        func folded(_ factors: [Int]) -> Int {
            precondition(!factors.isEmpty, "no factor to fold")
            guard factors.count > 1 else { return factors[0] }
            let b = block
            // In f32 (a plane's rows'), a product of powers of two is exact as it is.
            if factors.contains(where: { Aicode.shape(b.types[$0]).element == .f32 }) {
                return factors.dropFirst().reduce(castUnlessSame(factors[0], to: .f32)) { b.binary(.mul, $0, castUnlessSame($1, to: .f32)) }
            }
            return b.power16(factors.dropFirst().reduce(b.exponent16(factors[0])) { b.binary(.add, $0, b.exponent16($1)) })
        }

        /// **`v`'s true value**: its unit times each of its factors in turn, in its unit's element; plain, `v` itself.
        /// Factors in f32 (a plane's rows', `window`) multiply in f32: the true value may pass f16's range.
        public func real(_ v: Value) -> Value {
            guard !v.isTrue else { return v }
            let wide = v.factors.contains { Aicode.shape(block.types[$0]).element == .f32 }
            let e = wide ? .f32 : Aicode.shape(block.types[v.unit]).element
            return Value(v.factors.reduce(castUnlessSame(v.unit, to: e)) { block.binary(.mul, $0, castUnlessSame($1, to: e)) }, bounded: v.bounded)
        }

        func castUnlessSame(_ x: Int, to e: Aicode.Element) -> Int { block.castUnlessSame(x, to: e) }
        func shape(_ v: Value) -> [Int] { Aicode.shape(block.types[v.unit]).shape }
        func elementOf(_ v: Value) -> Aicode.Element { Aicode.shape(block.types[v.unit]).element }
    }
}
