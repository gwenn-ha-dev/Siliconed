import CoreAI
import Foundation
import Metal
import Synchronization

/// **What an operation takes alone on this Mac**, at its shape, in its elements, on its unit: the least a stage could spend
/// on it. A rate does not carry from a shape to another (`Aicode.Work`), so each is timed as it is, once
/// (`ThisMac.operations`), and never while anything else runs: its client asks for it, between two pieces of work.
public enum Ceiling {
    /// **A product, an attention or a convolution on a unit** (`Aicode.Work`), as a stage's calls executed it.
    public struct Operation: Hashable, Codable, Sendable {
        public let kind: Aicode.Work.Kind
        public let shape: [Int]
        public let elements: [Aicode.Element]
        public let masked, neural: Bool
        public let flops: Int
        /// What asked for it, where the model did not (`Aicode.Work.added`): the same seconds alone, `key` leaves it out.
        public private(set) var added: Aicode.Added?
        /// What the other unit computes meanwhile, over and over; nil, nothing: beside the ANE the GPU slows, and a share's
        /// floor is no sum of rates taken alone.
        private var other: Other?
        private indirect enum Other: Hashable, Codable, Sendable { case operation(Operation) }
        public var beside: Operation? { if case .operation(let o)? = other { o } else { nil } }

        public init(_ w: Aicode.Work, neural: Bool) {
            (kind, shape, elements, masked, flops, added) = (w.kind, w.shape, w.elements, w.masked, w.flops, w.added)
            self.neural = neural
        }

        /// As it is timed: whoever asked for it.
        public var alone: Operation {
            var o = self
            o.added = nil
            return o
        }

        /// The same while the other unit computes `o`.
        func beside(_ o: Operation) -> Operation {
            precondition(o.neural != neural, "\(key) beside \(o.key): one unit")
            var (mine, its) = (alone, o.alone)
            its.other = nil
            mine.other = .operation(its)
            return mine
        }

        /// What this Mac keeps it under.
        public var key: String {
            "\(neural ? "ane" : "gpu") \(kind.rawValue)\(masked ? " masked" : "") \(elements.map { "\($0)" }.joined(separator: ",")) "
                + shape.map(String.init).joined(separator: "x") + (beside.map { " beside \($0.key)" } ?? "")
        }
    }

    /// **What came of one**: its seconds, or why it could not be timed.
    public enum Outcome: Codable, Sendable, Equatable {
        case seconds(Double)
        case refused(String)
    }

    /// The operations of `functions`' calls, each function's work times its calls.
    static func counted(_ functions: [(work: [Aicode.Work], neural: Bool, calls: Int)]) -> [Operation: Int] {
        functions.reduce(into: [:]) { all, f in for w in f.work { all[Operation(w, neural: f.neural), default: 0] += f.calls } }
    }

    /// Those of `operations` this Mac has not timed under this system and this power source, the first asked first.
    public static func missing(_ operations: [Operation]) -> [Operation] {
        let known = ThisMac.current.operations
        var seen = Set<String>()
        return operations.filter { known[$0.key] == nil && seen.insert($0.key).inserted }
    }

    // MARK: - The function that runs one alone

    /// A call long enough for its own cost to be small beside its work, and no more copies than that takes.
    static let work = 20_000_000_000, most = 16, bytes = 512 << 20

    /// **`copies` of `o` in one function, each on operands of its own**; nil where its shape does not say how it is written.
    /// Codes come as codes and are read under a constant, the operands of Core AI's int8 product (`Block.w8a8`): what
    /// quantizes a stage's activations is around the product, not in it. The weights lie as each unit's functions read
    /// them: `[n, k]` turned in the function on the GPU, `[k, n]` on the ANE; a product by batches has one matrix for all.
    static func module(_ o: Operation, copies: Int) -> Aicode.Module? {
        let s = o.shape, floats = Set(o.elements.filter { $0 != .si8 })
        guard floats.count <= 1, floats.isSubset(of: [.f32, .f16, .bf16]) else { return nil }
        let e = floats.first ?? .f16
        var arguments: [(String, [Int], Aicode.Element)] = []
        let write: (Aicode.Block, [Int], inout Aicode.ScalingConstants) -> Int
        func real(_ b: Aicode.Block, _ v: Int, _ c: inout Aicode.ScalingConstants) -> Int {
            Aicode.shape(b.types[v]).element == .si8 ? b.dequantize(v, scale: b.scalar(1.0 / 128, e), axis: 0, constants: &c) : v
        }
        switch o.kind {
        case .product:
            guard s.count == 4, o.elements.count == 2 else { return nil }
            let (batch, rows, k, n) = (s[0], s[1], s[2], s[3]), turned = !o.neural && batch == 1
            arguments = [("x", [batch, rows, k], o.elements[0]), ("w", turned ? [1, n, k] : [1, k, n], o.elements[1])]
            write = { b, a, c in
                let x = real(b, a[0], &c), w = real(b, a[1], &c)
                return b.matmul(x, turned ? b.transpose(w, [0, 2, 1]) : w, result: Aicode.tensor([batch, rows, n], e))
            }
        case .attention:
            guard s.count == 9, s[3] == s[7], !o.elements.contains(.si8) else { return nil }
            let q = Array(s[0..<4]), k = Array(s[4..<8])
            arguments = [("q", q, e), ("k", k, e), ("v", Array(k.dropLast()) + [s[8]], e)] + (o.masked ? [("m", [q[2], k[2]], e)] : [])
            write = { b, a, _ in b.attention(a, scale: 1 / Double(q[3]).squareRoot(), symbol: "sdpa_ceiling_\(a[0])") }
        case .convolution:
            // x's rank, the kernel's and the result's are one.
            guard s.count % 3 == 0, [4, 5].contains(s.count / 3), !o.elements.contains(.si8) else { return nil }
            let r = s.count / 3, x = Array(s[0..<r]), w = Array(s[r..<2 * r]), y = Array(s[(2 * r)...])
            guard w[1] > 0, x[1] % w[1] == 0 else { return nil }
            var strides: [Int] = []
            for i in 2..<r {
                guard let d = stride(x[i], w[i], y[i]) else { return nil }
                strides.append(d)
            }
            arguments = [("x", x, e), ("w", w, e)]
            write = { b, a, _ in
                b.convolution(a[0], a[1], stride: strides, padding: strides.map { _ in 0 }, dilation: strides.map { _ in 1 }, groups: x[1] / w[1],
                              result: Aicode.tensor(y, e))
            }
        }
        var m = Aicode.Module(arguments: (0..<copies).flatMap { i in arguments.map { ("\($0.0)\(i)", Aicode.tensor($0.1, $0.2)) } })
        var constants = Aicode.ScalingConstants()
        for i in 0..<copies {
            m.outputs.append(("y\(i)", write(m.body, arguments.map { m.argument("\($0.0)\(i)") }, &constants)))
        }
        return m
    }

    /// The stride that takes `x`, its padding in it, to `y` under a kernel of `w`; nil, none does.
    static func stride(_ x: Int, _ w: Int, _ y: Int) -> Int? {
        guard x >= w, y > 0 else { return nil }
        return (1...max(1, x)).first { (x - w) / $0 + 1 == y }
    }

    /// How many copies of `o`, `bytes` an operand set, make a call that weighs, under what may be held.
    static func copies(_ o: Operation, bytes: Int, room: Int) -> Int {
        max(1, min(most, (work + o.flops - 1) / max(o.flops, 1), min(Self.bytes, room) / max(bytes, 1)))
    }

    // MARK: - Timing

    /// **`operations` timed one after the other**, each told as it ends and kept at once: a measure stopped (`stopped`, asked
    /// before each) loses nothing, and the next one takes up where it was. `budget`: what the process may hold. Not
    /// `keeping`, what this Mac keeps of them stays as it was: a second time is read against the first.
    public static func measure(_ operations: [Operation], on device: MTLDevice, budget: Int, keeping: Bool = true, stopped: () -> Bool,
                               told: (Int, Operation, Outcome) -> Void) async throws {
        guard !operations.isEmpty, let queue = device.makeCommandQueue() else { return }
        try await Functions.witness(device)
        let stream = SerialStream(commandQueue: queue)
        var idle: [Bool: Double] = [:]
        for (i, o) in operations.enumerated() {
            if stopped() { return }
            let outcome: Outcome
            do {
                if idle[o.neural] == nil {
                    // What a call costs that computes next to nothing, on this unit.
                    var m = Aicode.Module(arguments: [("x", Aicode.tensor([64, 64], .f16))])
                    m.outputs = [("y", m.body.binary(.add, m.argument("x"), m.argument("x")))]
                    idle[o.neural] = try await call(m, neural: o.neural, device, stream)
                }
                outcome = try await seconds(o, device, stream, idle: idle[o.neural]!, budget: budget)
            } catch { outcome = .refused("\(error)") }
            if keeping, case .seconds(let s) = outcome { try ThisMac.update { $0.keep(seconds: s, operation: o.key) } }
            told(i, o, outcome)
        }
    }

    private static func seconds(_ o: Operation, _ device: MTLDevice, _ stream: SerialStream, idle: Double, budget: Int) async throws -> Outcome {
        guard let one = module(o, copies: 1) else { return .refused("not written alone: \(o.key)") }
        var other: Aicode.Module?, held = Self.bytes(ahead)
        if let o = o.beside {
            guard let alone = module(o, copies: 1) else { return .refused("not written alone: \(o.key)") }
            // Long enough a call that the unit is never without one for long.
            other = module(o, copies: copies(o, bytes: Self.bytes(alone), room: (budget - Memory.footprint() - Stage.margin) / 4))
            held += Self.bytes(other!)
        }
        let bytes = Self.bytes(one), room = budget - Memory.footprint() - Stage.margin - held
        guard bytes <= room else { return .refused("\(bytes) bytes of operands, \(max(0, room)) left under the limit") }
        let n = copies(o, bytes: bytes, room: room / 2), m = n == 1 ? one : module(o, copies: n)!
        // At 0, it costs less than what tells two calls apart.
        return .seconds(max(0, try await call(m, neural: o.neural, beside: other, device, stream) - idle) / Double(n))
    }

    /// The arguments and the results of `m`, laid as its unit takes them.
    private static func tensors(_ m: Aicode.Module) -> [(name: String, shape: [Int], type: NDArray.ScalarType, strides: [Int])] {
        let s = Block.Signature(m)
        return (s.inputs + s.outputs).map { name, shape, type in
            // A row Core AI's GPU would pad, padded, as a stage of bands lays it; a short one fused, as every function's.
            let whole = Layout.fused(shape, element: Layout.element(type)) == Layout.trimmed(shape), trimmed = Layout.trimmed(shape)
            let padded = whole ? Layout.padded(trimmed, type) : []
            return (name, shape, type, padded == Layout.rowMajor(trimmed) ? [] : padded)
        }
    }

    private static func bytes(_ m: Aicode.Module) -> Int {
        tensors(m).reduce(0) { $0 + Arena.aligned(Layout.paddedBytes(Layout.trimmed($1.shape), $1.type)) }
    }

    /// What runs on the GPU ahead of an operation while the CPU encodes it (`call`): a product of 17 GFLOP.
    static var ahead: Aicode.Module {
        let side = [1, 2048, 2048]
        var m = Aicode.Module(arguments: [("ahead_x", Aicode.tensor(side, .f16)), ("ahead_w", Aicode.tensor(side, .f16))])
        m.outputs = [("ahead_y", m.body.matmul(m.argument("ahead_x"), m.argument("ahead_w"), result: Aicode.tensor(side, .f16)))]
        return m
    }

    /// **What a call of `m` takes on its unit**, after two that warm it: over 9 calls and 60 ms, a second at most past its
    /// third.
    ///
    /// On the GPU, its own time and not the CPU's: the call is encoded while others run (`ahead`, as many as its encoding
    /// lasts), and lasts from their end to its own, the arena's one tracked heap ordering them. A stage's calls are put
    /// ahead the same way. Waited for alone, a call told its encoding too, 50 µs an operation in it (the M5 Pro), more
    /// than a product of one row computes: a stage of such products summed to 113 % of the seconds it took. The median:
    /// a difference of two ends errs both ways.
    ///
    /// On the ANE, from the call to its return, the least: a stage waits for each the same way. `beside`, the other unit's,
    /// called over and over meanwhile: the median then, the least being the call the other unit left alone.
    static func call(_ m: Aicode.Module, neural: Bool, beside: Aicode.Module? = nil, _ device: MTLDevice, _ stream: SerialStream) async throws -> Double {
        let size = bytes(m), other = beside.map(bytes) ?? 0
        let arena = try Arena(device, bytes: size + (neural ? 0 : bytes(ahead)), apart: neural ? size : 0)
        // Its own arena: the heap of the first would order the GPU's calls of both.
        let others = try beside.map { _ in try Arena(device, bytes: other, apart: neural ? 0 : other) }
        func bound(_ m: Aicode.Module, neural: Bool, in arena: Arena) async throws -> (InferenceFunction, inputs: [String: View], outputs: [(String, View)]) {
            var views: [String: View] = [:]
            for t in tensors(m) {
                let element = Layout.element(t.type)
                if neural {
                    let key = arena.take(surface: t.shape, element: element)
                    fill(arena.pointer(key), t.shape.reduce(1, *) * element, t.type)
                    views[t.name] = View(buffer: arena.buffer(key), type: t.type, shape: t.shape, surface: arena.surface(key))
                } else {
                    let length = Layout.paddedBytes(Layout.trimmed(t.shape), t.type), key = arena.take(length)
                    fill(arena.pointer(key), length, t.type)
                    views[t.name] = View(buffer: arena.buffer(key), type: t.type, shape: t.strides.isEmpty ? t.shape : Layout.trimmed(t.shape), strides: t.strides)
                }
            }
            let asset = Functions.folder.appendingPathComponent("\(try Functions.named(m, prefix: "ceiling")).aimodel")
            return (try await Functions.load(asset, unit: neural ? .neuralEngine : .gpu),
                    Dictionary(uniqueKeysWithValues: m.argumentNames.map { ($0, views[$0]!) }), m.outputs.map { ($0.name, views[$0.name]!) })
        }
        let f = try await bound(m, neural: neural, in: arena), before = neural ? nil : try await bound(ahead, neural: false, in: arena)
        var company: Company?
        if let beside, let others { company = try await Company(try await bound(beside, neural: !neural, in: others), neural: !neural, device) }
        var plugs = 1
        /// Nil: encoded too late, what ran ahead already done; more goes ahead next.
        func timed() async throws -> Double? {
            guard let before else {
                let t = DispatchTime.now().uptimeNanoseconds
                try await Run.neural(f.0, inputs: f.inputs, outputs: f.outputs)
                return Functions.seconds(since: t)
            }
            for _ in 0..<plugs { _ = try await Run.encode(before.0, stream, inputs: before.inputs, outputs: before.outputs) }
            let from = stream.done()
            _ = try await Run.encode(f.0, stream, inputs: f.inputs, outputs: f.outputs)
            let encoded = DispatchTime.now().uptimeNanoseconds, to = stream.done()
            let (a, b) = (await from.value, await to.value)
            if encoded >= a, plugs < 64 { plugs *= 2; return nil }
            return Double(b > a ? b - a : 0) / 1e9
        }
        var taken: [Double] = [], failure: Error?
        do {
            for _ in 0..<2 { _ = try await timed() }
            let start = DispatchTime.now().uptimeNanoseconds
            while taken.count < 3 || ((taken.count < 9 || Functions.seconds(since: start) < 0.06) && Functions.seconds(since: start) < 1) {
                if let s = try await timed() { taken.append(s) }
            }
        } catch { failure = error }
        // Nothing of either unit left running on the arenas, whatever was thrown.
        await Run.finish(stream)
        do { try await company?.stop() } catch { failure = failure ?? error }
        withExtendedLifetime((arena, others)) {}
        if let failure { throw failure }
        return neural && beside == nil ? taken.min()! : taken.sorted()[taken.count / 2]
    }

    /// **A unit kept at one function** while the other's calls are timed: the ANE's calls one after the other, the GPU's two
    /// in turn on the stream, so that it is never without one. Made once its first two are done.
    private final class Company: Sendable {
        /// Read by its calls alone, their arena kept until `stop` returned.
        private nonisolated(unsafe) let f: (InferenceFunction, inputs: [String: View], outputs: [(String, View)])
        private let neural: Bool
        private let stream: SerialStream
        private let stopping = Mutex(false)
        private let running = Mutex<Task<Void, Error>?>(nil)

        init(_ f: (InferenceFunction, inputs: [String: View], outputs: [(String, View)]), neural: Bool, _ device: MTLDevice) async throws {
            guard let queue = device.makeCommandQueue() else { throw Failure("no command queue") }
            (self.f, self.neural, stream) = (f, neural, SerialStream(commandQueue: queue))
            for _ in 0..<2 { _ = await (try await call())?.value }
            running.withLock { $0 = Task { try await self.run() } }
        }

        /// One more call: the ANE's done, the GPU's put on the stream, the task done when it is.
        private func call() async throws -> Task<UInt64, Never>? {
            if neural {
                try await Run.neural(f.0, inputs: f.inputs, outputs: f.outputs)
                return nil
            }
            _ = try await Run.encode(f.0, stream, inputs: f.inputs, outputs: f.outputs)
            return stream.done()
        }

        private func run() async throws {
            var last: Task<UInt64, Never>?, failure: Error?
            while failure == nil, !stopping.withLock({ $0 }) {
                do {
                    let next = try await call()
                    _ = await last?.value
                    last = next
                } catch { failure = error }
            }
            await Run.finish(stream)
            if let failure { throw failure }
        }

        /// Its last call done.
        func stop() async throws {
            stopping.withLock { $0 = true }
            try await running.withLock { $0 }?.value
        }
    }

    /// Values drawn once and repeated: none zero (a unit may skip them), none that leaves the normals once summed.
    private static func fill(_ p: UnsafeMutableRawPointer, _ bytes: Int, _ type: NDArray.ScalarType) {
        var state: UInt64 = 31
        func next() -> UInt64 { state = state &* 6364136223846793005 &+ 1442695040888963407; return state >> 33 }
        func value() -> Float { (Float(next() % 1000 + 24) / 1024) * (next() % 2 == 0 ? 1 : -1) / 16 }
        let page = 1 << 14
        let drawn: [UInt8] = switch type {
        case .int8: (0..<page).map { _ in UInt8(next() % 127 + 1) ^ (next() % 2 == 0 ? 0 : 0x80) }
        case .float32: (0..<page / 4).flatMap { _ in withUnsafeBytes(of: value()) { Array($0) } }
        case .bfloat16: (0..<page / 2).flatMap { _ in withUnsafeBytes(of: UInt16(value().bitPattern >> 16)) { Array($0) } }
        default: (0..<page / 2).flatMap { _ in withUnsafeBytes(of: Float16(value())) { Array($0) } }
        }
        drawn.withUnsafeBytes { d in
            var at = 0
            while at < bytes { memcpy(p + at, d.baseAddress!, min(page, bytes - at)); at += page }
        }
    }
}
