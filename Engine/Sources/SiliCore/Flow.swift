import CoreAI
import Foundation

/// **A step written once, emitted in the arithmetic of the rows it computes.** A client writes its step as operations
/// of sense on values — a norm, a product, the stream's update, an activation, an attention — read from and written to
/// named arguments; the engine emits each operation in one of two arithmetics, which the client never names:
///
///     plain     each op as written, in the element of the file's format (bf16: a transformer's Standard, the
///               Compact's activations beside its codes; f32: a network whose reference computes in f32), f32 where the client
///               widens it: the GPU's rows of a model's own arithmetic. `rounded()` and `wide()` are the client's word
///               on where a value comes back to that element or leaves it.
///     guarded   f16 under the guard (`Guard.swift`, `Neural.swift`): a value travels as (unit, factors), each factor a
///               power of two a row, never multiplied while no op reads the true value; every product's input brought
///               under its target, the stream held in [2¹³, 2¹⁴] by its own update rule, a gate held as (ĝ, G) computed in
///               the graph. The ANE's rows (`neural`: its products q64 on its copy of the codes), and the Compact's on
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
        /// product reads without ranging it first.
        public struct Value {
            public let unit: Int
            public let factors: [Int]
            public let bounded: Bool
            public let under: Int?
            public init(_ unit: Int, factors: [Int] = [], bounded: Bool = false, under: Int? = nil) {
                self.unit = unit; self.factors = factors; self.bounded = bounded; self.under = under
            }
            public var isTrue: Bool { factors.isEmpty }
        }

        /// What an argument is, as the declaration says it (`Context`): rows of a per-row tensor (`count`, all its rows,
        /// read where the step reads it whole; `factor`, its factor's argument where it is declared with one), a weight
        /// placed (`transposed`: laid `[out, in]` as the file lays it, the product `x · Wᵀ`), a tensor of `bytes`, which its
        /// client writes in the flow's element.
        public enum Argument: Sendable, Equatable {
            case rows(width: Int, element: Aicode.Element, count: Int, whole: Bool, factor: String?)
            case weight(shape: [Int], element: Aicode.Element, transposed: Bool)
            case tensor(bytes: Int)
        }

        /// **What the engine tells a flow of its arguments** by their names (an input, or an output): nil for a name the
        /// declaration does not hold.
        public struct Context: @unchecked Sendable {
            public let argument: @Sendable (_ name: String, _ input: Bool) -> Argument?
            public init(_ argument: @escaping @Sendable (String, Bool) -> Argument?) { self.argument = argument }
            /// A table, for a step built by hand (a test's).
            public static func table(_ t: [String: Argument]) -> Context { Context { name, _ in t[name] } }
        }

        public let emission: Emission
        /// The call's rows.
        public let rows: Int
        /// A tapped run's function: `tap` writes.
        public let tapped: Bool
        /// The step's context.
        let context: Context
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

        /// The argument `name` of `type`: made at its first read (the first run), the module's after.
        func argument(_ name: String, _ type: Entry) -> Int {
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

        func declared(_ name: String, input: Bool) -> Argument {
            guard let a = context.argument(name, input) else { preconditionFailure("\(name): nothing the declaration holds") }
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

        // MARK: - Reading

        /// **Per-row tensor `name`'s rows of this call** (all its rows where the step reads it whole), `[1, rows, width]`
        /// unless `shape` (the same elements) says otherwise. Guarded, a tensor declared with a factor comes with it, at
        /// `[1, rows, 1]`.
        public func rows(_ name: String, shape: [Int]? = nil) -> Value {
            guard case .rows(let width, let element, let count, let whole, let factor) = declared(name, input: true) else {
                preconditionFailure("\(name): no per-row tensor")
            }
            let n = whole ? count : rows
            let s = shape ?? [1, n, width]
            precondition(s.reduce(1, *) == n * width, "\(name): \(s) for \(n) rows of \(width)")
            let u = argument(name, Aicode.tensor(s, element))
            guard let factor else { return Value(u) }
            precondition(emission.isGuarded, "\(name): a factor in the plain emission")
            precondition(shape == nil, "\(name): its factor reads its rows as they lie")
            guard case .rows(1, let fe, _, _, _) = declared(factor, input: true) else { preconditionFailure("\(factor): no factor of one column") }
            return Value(u, factors: [castUnlessSame(argument(factor, Aicode.tensor([1, n, 1], fe)), to: .f16)])
        }

        /// **Tensor `name`** at `shape`, in `element` (the emission's unless told: `element`). `wide`: f32 where the model
        /// computes it in f32 (plain; f16 under the guard, as ever). `bounded`: a true value bounded by construction, which
        /// the client knows and the flow cannot see (a `tanh` an edge computed): what the stream's update multiplies as it is.
        public func tensor(_ name: String, _ shape: [Int], _ element: Aicode.Element? = nil, wide: Bool = false, bounded: Bool = false) -> Value {
            guard case .tensor(let bytes) = declared(name, input: true) else { preconditionFailure("\(name): no tensor") }
            let e = element ?? (wide && !emission.isGuarded ? .f32 : self.element)
            precondition(e.bytes(shape.reduce(1, *)) <= bytes, "\(name): \(shape) past its \(bytes) bytes")
            return Value(argument(name, Aicode.tensor(shape, e)), bounded: bounded)
        }

        /// **Weight `name` as it is placed** (a gain, a bias): its layout's shape and element.
        public func weight(_ name: String) -> Value {
            guard case .weight(let shape, let element, _) = declared(name, input: true) else { preconditionFailure("\(name): no weight") }
            return Value(argument(name, Aicode.tensor(shape, element)))
        }

        func weightArgument(_ name: String) -> (shape: [Int], element: Aicode.Element, transposed: Bool) {
            guard case .weight(let shape, let element, let transposed) = declared(name, input: true) else { preconditionFailure("\(name): no weight") }
            return (shape, element, transposed)
        }

        // MARK: - Writing

        /// **`v` written to `name`**: rows of a per-row tensor in its element — guarded, with its factor where the tensor is
        /// declared with one (the unit, the factors' product; a true value brought under 2¹⁴ first), its true value
        /// otherwise —, or a tensor.
        public func write(_ name: String, _ v: Value) {
            switch declared(name, input: false) {
            case .rows(_, let element, _, _, let factor):
                guard let factor else {
                    let u = castUnlessSame(real(v).unit, to: element)
                    output(name, u)
                    return
                }
                precondition(emission.isGuarded, "\(name): a factor in the plain emission")
                let kept: (unit: Int, factor: Int) = v.isTrue ? block.ranged16(castUnlessSame(v.unit, to: .f16), under: 14) : (v.unit, folded(v.factors))
                let (u, f) = kept
                guard case .rows(1, let fe, _, _, _) = declared(factor, input: false) else { preconditionFailure("\(factor): no factor of one column") }
                let (cu, cf) = (castUnlessSame(u, to: element), castUnlessSame(f, to: fe))
                output(name, cu)
                output(factor, cf)
            case .tensor:
                output(name, real(v).unit)
            case .weight:
                preconditionFailure("\(name): a weight written")
            }
        }

        /// **What a check listens to** (`Block.Step.taps`): `v`'s true value into per-row tensor `name`, in its element —
        /// in a tapped run's function alone (the GPU's). A kept value's factors multiplied out in f32, then one rounding to
        /// the element: a value under several (a feed-forward's, F₂ F₂ g₁ g₃ g₄) leaves f16 partway through their product
        /// where its true value does not; each product by a power of two is exact in f32.
        public func tap(_ name: String, _ v: Value) {
            guard tapped else { return }
            guard case .rows(_, let element, _, _, _) = declared(name, input: false) else { preconditionFailure("\(name): no per-row tensor") }
            let t = v.isTrue ? v.unit : real(Value(castUnlessSame(v.unit, to: .f32), factors: v.factors)).unit
            output(name, castUnlessSame(t, to: element))
        }

        /// An output once: the same value written twice under one name (a factor three products share) is written once.
        private func output(_ name: String, _ value: Int) {
            if let w = written[name] { precondition(w == value, "\(name): written twice, two values"); return }
            written[name] = value
            outputs.append((name, value))
        }

        // MARK: - The guard's factors

        /// The product of powers of two `factors`: one as it is; several by their exponents summed (`exponent16`), so
        /// that no partial product leaves f16 where the whole does not.
        func folded(_ factors: [Int]) -> Int {
            precondition(!factors.isEmpty, "no factor to fold")
            guard factors.count > 1 else { return factors[0] }
            let b = block
            return b.power16(factors.dropFirst().reduce(b.exponent16(factors[0])) { b.binary(.add, $0, b.exponent16($1)) })
        }

        /// **`v`'s true value**: its unit times each of its factors in turn, in its unit's element; plain, `v` itself.
        public func real(_ v: Value) -> Value {
            guard !v.isTrue else { return v }
            let e = Aicode.shape(block.types[v.unit]).element
            return Value(v.factors.reduce(v.unit) { block.binary(.mul, $0, castUnlessSame($1, to: e)) }, bounded: v.bounded)
        }

        func castUnlessSame(_ x: Int, to e: Aicode.Element) -> Int { block.castUnlessSame(x, to: e) }
        func shape(_ v: Value) -> [Int] { Aicode.shape(block.types[v.unit]).shape }
        func elementOf(_ v: Value) -> Aicode.Element { Aicode.shape(block.types[v.unit]).element }
    }
}
