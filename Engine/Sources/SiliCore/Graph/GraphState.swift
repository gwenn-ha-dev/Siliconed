import Foundation

/// **A program whose state the engine holds from a call to the next** (`GraphTraced` run again on one stage): each input
/// that an output of the same name answers is held, a tensor of the stage at its capacity, the output giving the rows
/// to append along the one axis where their shapes differ; the count of rows held so far is the engine's, given to the
/// program under the input the client names, and bounded by the capacity.
///
///     the program                          the state
///     an input `x` [.., capacity, ..]      held on the stage, zeroed at its opening, never given nor read back
///     an output `x` [.., n, ..]            its n rows written into `x` at the count (`place`), past the run
///     the count's input (int32, one)       the rows held before the run: what of `x` the program may read
///     the other inputs, outputs            given and read back at each run, as `GraphTraced.run`'s
///
/// The state is tensors of the stage (`declaration`): its bytes at the capacity are in the stage's plan, refused where
/// they pass memmax like any other tensor's; the capacity is a size of the program, its client's to choose. The rows
/// are copied by the CPU once the run's stream is done: the outputs' few rows, not the state whole (a ping-pong of two
/// copies would hold the state twice).
///
/// **Readers** (`readers`): the same program at more rows a run, on the same stage, its weights and its state the same tensors, the
/// rest its own. A run of theirs may count fewer rows than it computes: the rows past them are never read, and a sequence of any
/// length is read by functions of fixed shapes, none compiled for it. One call of a function in flight: what Core AI holds under
/// theirs is the weights' room for as long as the stage lives (rows of 128, 256, 512 a run on an M1 Pro of 16 GB: 1.9, 3.5 and
/// 3.5 GB where the step alone holds 24 MB, some of 36 groups then read again at every step).
public struct GraphState: Sendable {
    public let traced: GraphTraced
    /// The input the count is given under (`counter`).
    public let counter: String
    public let held: [Held]
    public let readers: [Reader]

    /// The program at `rows` rows a run, and the state as it gives it.
    public struct Reader: Sendable {
        let traced: GraphTraced
        let held: [Held]
        public var rows: Int { held[0].rows }
    }

    /// **A value held**: the input's (and output's) name, the axis its rows lie along, the input's shape at the program's
    /// sizes (its capacity on `axis`), the rows an output gives, its element's bytes; the tensors of the stage it lies in.
    public struct Held: Sendable, Equatable {
        public let name: String
        public let axis: Int
        public let shape: [Int]
        public let rows: Int
        public let size: Int
        let input: String, output: String
        public var capacity: Int { shape[axis] }
        /// Its bytes on the stage.
        public var bytes: Int { shape.reduce(1, *) * size }
    }

    /// **The state of `traced`**, its count given under the input `counter` (an int32 of one element); `readers`, the same graph at
    /// more rows a run and the same capacity.
    public init(_ traced: GraphTraced, counter: String, readers: [GraphTraced] = []) throws {
        (self.traced, self.counter, held) = (traced, counter, try Self.held(traced, counter: counter))
        let names = Set(held.map(\.name))
        self.readers = try readers.map { traced in
            var own = traced
            own.shared = names
            own.inFlight = 1
            own.prefix = "\(try Self.held(traced, counter: counter)[0].rows)/"
            return Reader(traced: own, held: try Self.held(own, counter: counter))
        }.sorted { $0.rows > $1.rows }
        for r in self.readers where r.traced.graph.name != traced.graph.name || r.held.map(\.name) != held.map(\.name) || r.held.map(\.shape) != held.map(\.shape) {
            throw Failure("\(traced.graph.name): a reader of \(r.rows) rows of another graph or another state")
        }
        guard Set(self.readers.map(\.rows) + [rows]).count == readers.count + 1 else { throw Failure("\(traced.graph.name): two programs of as many rows") }
    }

    static func held(_ traced: GraphTraced, counter: String) throws -> [Held] {
        func refuse(_ why: String) -> Failure { Failure("\(traced.graph.name): \(why)") }
        guard traced.inputs.contains(counter) else { throw refuse("no input \(counter) to give the count under") }
        let c = try traced.type(of: counter)
        guard c.element == "int32", try c.shape(traced.sizes).reduce(1, *) == 1 else { throw refuse("the count \(counter) is \(c.element) of \(c.shape), not one int32") }
        var held: [Held] = []
        for (name, value) in traced.outputs where traced.inputs.contains(name) {
            let i = try traced.type(of: name), o = try traced.type(of: value)
            let axes = i.shape.indices.filter { $0 >= o.shape.count || i.shape[$0] != o.shape[$0] }
            guard i.element == o.element, i.shape.count == o.shape.count, axes.count == 1, let a = axes.first
            else { throw refuse("\(name) held of \(i.element) \(i.shape), its rows \(o.element) \(o.shape): not one axis apart") }
            let shape = try i.shape(traced.sizes), rows = try o.shape(traced.sizes)[a]
            guard rows <= shape[a] else { throw refuse("\(name) gives \(rows) rows, it holds \(shape[a])") }
            held.append(Held(name: name, axis: a, shape: shape, rows: rows, size: GraphTraced.size(try GraphTraced.element(i.element)),
                             input: traced.tensor(traced.storage[name]!), output: traced.tensor(traced.storage[value]!)))
        }
        guard !held.isEmpty else { throw refuse("no input an output of its name answers: no state") }
        guard Set(held.map(\.capacity)).count == 1, Set(held.map(\.rows)).count == 1
        else { throw refuse("its held values of capacities \(held.map(\.capacity)) and rows \(held.map(\.rows)): one count for all") }
        return held
    }

    /// **Rows kept past their stage** (`Session.kept`): each held value's, by its name, as the program's element lies.
    public struct Kept: Sendable {
        public let rows: Int
        let values: [String: Data]
        public var bytes: Int { values.values.reduce(0) { $0 + $1.count } }
    }

    /// The rows each value holds; those a run appends.
    public var capacity: Int { held[0].capacity }
    public var rows: Int { held[0].rows }
    /// **The state's bytes on the stage**, at its capacity.
    public var bytes: Int { held.map(\.bytes).reduce(0, +) }

    /// **What it needs** (`GraphTraced.declaration`, run again): the held values tensors of the stage at their capacity,
    /// in its plan. **Two calls of a function in flight** (`Stage.Declaration.inFlight`): a run is a few rows through the
    /// same function, layer after layer, calls so short that one waiting for the last left the GPU idle between them.
    public func declaration(_ name: String, ranks: [String: LowRank.Layout] = [:]) throws -> Stage.Declaration {
        var d = try traced.declaration(name, ranks: ranks, again: true)
        for r in readers {
            let more = try r.traced.declaration(name, ranks: ranks, again: true)
            guard Set(more.groups.keys) == Set(d.groups.keys) else { throw Failure("\(name): a reader of other weights") }
            let tensors = Set(d.tensors.map(\.name)), residents = Set(d.residents.map(\.name))
            d.tensors += more.tensors.filter { !tensors.contains($0.name) }
            d.residents += more.residents.filter { !residents.contains($0.name) }
            d.functions.merge(more.functions) { a, _ in a }
        }
        d.inFlight = 2
        return d
    }

    /// **`rows` rows of `from` (a value's shape but `rows` on `axis`) written into `into` (its shape, `capacity` on `axis`)
    /// from row `at`**: each run of the axes before `axis` one copy of `rows` times the inner bytes; `of`, the rows `from` lies in
    /// (`rows` by default), those past `rows` left.
    static func place(_ from: UnsafeRawPointer, rows: Int, of given: Int? = nil, into: UnsafeMutableRawPointer, at: Int, shape: [Int], axis: Int, size: Int) {
        let outer = shape[..<axis].reduce(1, *), inner = shape[(axis + 1)...].reduce(1, *) * size, capacity = shape[axis]
        for o in 0..<outer {
            memcpy(into + (o * capacity + at) * inner, from + o * (given ?? rows) * inner, rows * inner)
        }
    }

    /// **The count past `n` rows more on `count` held**: refused past the capacity.
    public func counted(_ count: Int, more n: Int) throws -> Int {
        guard count + n <= capacity else { throw Failure("\(traced.graph.name): \(n) rows more on \(count) held pass its capacity \(capacity)") }
        return count + n
    }

    /// **The state held on `stage`** (opened from `declaration`), empty.
    public func session(on stage: Stage) -> Session { Session(self, stage) }

    /// **A state on its stage**: the count of rows held, the runs that append to it, the rows given whole (a program
    /// before it, run once on another stage, gives the first rows).
    public final class Session: @unchecked Sendable {
        public let state: GraphState
        let stage: Stage
        /// The rows each held value holds so far.
        public private(set) var count = 0

        init(_ state: GraphState, _ stage: Stage) { (self.state, self.stage) = (state, stage) }

        /// **`rows` rows given whole**, by the held values' names, in f32 (each a value's shape but `rows` on its axis),
        /// in place of what it held: the count `rows`.
        public func start(_ values: [String: [Float]], rows: Int) throws {
            _ = try state.counted(0, more: rows)
            for h in state.held {
                var shape = h.shape
                shape[h.axis] = rows
                guard let x = values[h.name], x.count == shape.reduce(1, *)
                else { throw Failure("\(state.traced.graph.name): \(h.name) given \(values[h.name]?.count ?? 0) values, not \(shape)") }
                let e = try GraphTraced.element(try state.traced.type(of: h.name).element)
                var bytes = [UInt8](repeating: 0, count: x.count * h.size)
                try bytes.withUnsafeMutableBytes { try GraphTraced.write(x.map(Double.init), e, into: $0.baseAddress!) }
                bytes.withUnsafeBytes {
                    GraphState.place($0.baseAddress!, rows: rows, into: stage.pointer(h.input), at: 0, shape: h.shape, axis: h.axis, size: h.size)
                }
            }
            count = rows
        }

        /// The bytes `kept(rows)` takes.
        public func bytes(_ rows: Int) -> Int { state.held.reduce(0) { $0 + $1.bytes / $1.capacity * rows } }

        /// **The first `rows` rows of what it holds**, copied: what `start` takes back on another stage, whatever its capacity.
        public func kept(_ rows: Int) -> Kept {
            precondition(rows <= count, "\(rows) rows kept of \(count) held")
            var values: [String: Data] = [:]
            for h in state.held {
                let outer = h.shape[..<h.axis].reduce(1, *), inner = h.shape[(h.axis + 1)...].reduce(1, *) * h.size, from = stage.pointer(h.input)
                var data = Data(count: outer * rows * inner)
                data.withUnsafeMutableBytes { into in
                    for o in 0..<outer { memcpy(into.baseAddress! + o * rows * inner, from + o * h.capacity * inner, rows * inner) }
                }
                values[h.name] = data
            }
            return Kept(rows: rows, values: values)
        }

        /// **`kept` in place of what it held**: the count its rows.
        public func start(_ kept: Kept) throws {
            _ = try state.counted(0, more: kept.rows)
            for h in state.held {
                guard let data = kept.values[h.name], data.count == h.bytes / h.capacity * kept.rows else {
                    throw Failure("\(state.traced.graph.name): \(h.name) kept of \(kept.values[h.name]?.count ?? 0) bytes, not \(kept.rows) rows of its own")
                }
                data.withUnsafeBytes {
                    GraphState.place($0.baseAddress!, rows: kept.rows, into: stage.pointer(h.input), at: 0, shape: h.shape, axis: h.axis, size: h.size)
                }
            }
            count = kept.rows
        }

        /// **A run of `reader` on what it holds**, the first `rows` of its rows counted: `given` at the reader's rows, whatever lies
        /// past `rows`. Its other outputs are of the rows it computes, the last of them past `rows`: none is given back.
        public func read(_ reader: Reader, rows: Int, given: [String: HostTensor], files: [SafeTensors]) async throws {
            precondition(rows > 0 && rows <= reader.rows, "\(rows) rows counted of \(reader.rows)")
            let next = try state.counted(count, more: rows)
            _ = try await run(reader.traced, reader.held, rows: rows, given: given, files: files, ranks: [:])
            count = next
        }

        private func run(_ traced: GraphTraced, _ held: [Held], rows: Int, given: [String: HostTensor], files: [SafeTensors],
                         ranks: [String: LowRank.Layout]) async throws -> [String: [Float]] {
            var given = given
            given[state.counter] = HostTensor(element: "int32", shape: [1], real: [Double(count)])
            let out = try await traced.run(stage, given: given, files: files, ranks: ranks, held: Set(held.map(\.name)))
            // The run's stream is done (`GraphTraced.run`): its rows are read where they lie.
            for h in held {
                GraphState.place(stage.pointer(h.output), rows: rows, of: h.rows, into: stage.pointer(h.input), at: count, shape: h.shape, axis: h.axis, size: h.size)
            }
            return out
        }

        /// **A run on what it holds**: `given` the other inputs (the count's the engine's); each held value's rows the
        /// run gives appended at the count, the count past them; the other outputs read back. Refused before it runs
        /// where its rows would pass the capacity.
        public func run(given: [String: HostTensor], files: [SafeTensors], ranks: [String: LowRank.Layout] = [:]) async throws -> [String: [Float]] {
            let next = try state.counted(count, more: state.rows)
            let out = try await run(state.traced, state.held, rows: state.rows, given: given, files: files, ranks: ranks)
            count = next
            return out
        }
    }
}
