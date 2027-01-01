import Foundation

extension GraphTraced {
    /// **The program on `stage`** (opened from `declaration`, the low-rank factors written): `given` the inputs by their names,
    /// in f32, written in their types; the outputs read back in f32, by their names. `taps`: calls (`calls`) whose first
    /// result is read back too, under the call's name, as soon as it returns (a check's: what a reference holds midway).
    /// `held`: the inputs the stage holds from a run to the next (`GraphState`), neither given nor written, and the outputs
    /// of their names, left on the stage unread.
    public func run(_ stage: Stage, given: [String: HostTensor], files: [SafeTensors], ranks: [String: LowRank.Layout] = [:],
                    taps: Set<String> = [], held: Set<String> = []) async throws -> [String: [Float]] {
        var out: [String: [Float]] = [:]
        for v in inputs where !held.contains(v) {
            guard let x = given[v] else { throw Failure("\(graph.name): no input \(v)") }
            let t = types[v]!, shape = try t.shape(sizes)
            guard x.shape.reduce(1, *) == shape.reduce(1, *) else { throw Failure("\(graph.name): \(v) of \(x.shape), not \(shape)") }
            try Self.write(x.real, try Self.element(t.element), into: stage.pointer(tensor(v)))
        }
        for (v, x) in fixed { try Self.write(x.real, try Self.element(types[v]!.element), into: stage.pointer(tensor(v))) }
        let fed = host.filter { fixed[$0] == nil }
        if !fed.isEmpty {
            var known = given
            for c in variant.constants { known[c.name] = try HostTensor(c) }
            for (v, x) in try program.tables(fed, given: known) { try Self.write(x.real, try Self.element(types[v]!.element), into: stage.pointer(tensor(v))) }
        }
        for g in gathers { try gather(g, given: given, files: files, into: stage.pointer(tensor(g.value))) }
        // **Each call put on the stream as the one before runs** (`Block.encode`'s rules): the values crossing functions
        // lie on the arena's heap, which Metal orders whatever their views; a function's call waits for the one
        // `Declaration.inFlight` before it (each in flight has its set of Core AI's intermediates, as its share was read);
        // a buffer seen for the first time, a view off a
        // page, a slot of the ring given back, the signal and a value read back wait for the stream. Waited call by call,
        // a program of short calls left the GPU idle between them (24 runs of 10 calls, 0.90 s of gaps in a
        // pass of 1.98 s).
        var marks: [String: [Task<UInt64, Never>]] = [:], last: Task<UInt64, Never>?
        func settled() async { _ = await last?.value }
        let running = Mark(.run, stage.plan.declaration.name)
        defer { running?.end() }
        let inFlight = self.inFlight ?? stage.plan.declaration.inFlight
        var called = 0
        // What its calls execute (`Stages.Ran`): told at the run's end, a program that holds a state from a run to the next
        // — hundreds of short runs — at its stage's close, once.
        var ran = held.isEmpty ? Stages.Ran() : stage.ran
        for s in steps {
            var inputs: [String: View] = [:]
            for (k, v) in s.reads.enumerated() { inputs["r\(k)"] = try view(stage, v) }
            // A call's weights its group's (kept, or the ring's next read), an edge's residents.
            var held: Stage.Held? = nil
            if let call = s.call {
                let t = DispatchTime.now().uptimeNanoseconds
                held = try await stage.acquire(call)
                if stage.traced { ran.waits.append(Stages.Called(kind: .ring, step: "weights", group: 0, place: 0, start: t, end: DispatchTime.now().uptimeNanoseconds)) }
            }
            for (k, w) in s.weights.enumerated() {
                let r = Self.ranked(w, s.rank)
                func placed(_ suffix: String) throws -> Placed {
                    guard let p = held.map({ $0.weights[w + suffix] }) ?? stage.residents[r + suffix] else { throw Failure("\(graph.name): \(r)\(suffix) not placed") }
                    return p
                }
                if codes[r] != nil {
                    (inputs["w\(k)"], inputs["w\(k)_scale"]) = (stage.view(try placed("")), stage.view(try placed("_scale")))
                } else {
                    inputs["w\(k)"] = stage.view(try placed(""), try self.held(w, rank: s.rank).flat)
                }
            }
            for p in ranks.isEmpty ? [] : try products(of: s) {
                guard let l = ranks[p.name] else { continue }
                let shapes = l.shapes(inn: p.inn, out: p.out), at = Self.prefix(s) + p.name
                inputs[Self.argument(p.name) + "_down"] = stage.view(at + "_down", shapes.down, .bfloat16)
                inputs[Self.argument(p.name) + "_up"] = stage.view(at + "_up", shapes.up, .bfloat16)
            }
            let outs = try s.writes.enumerated().map { ("o\($0.offset)", try view(stage, $0.element)) }
            let views = Array(inputs.values) + outs.map(\.1)
            if let m = marks[s.function], m.count == inFlight {
                _ = await m[0].value
                marks[s.function]!.removeFirst()
            }
            let buffers = views.map { ObjectIdentifier($0.buffer) }
            if !buffers.allSatisfy(stage.seen.contains) {
                await settled()
                stage.seen.formUnion(buffers)
            }
            if views.contains(where: { $0.offset % Arena.page != 0 }) { await settled() }
            let mark = Mark(.call, in: running, "gpu \(s.call ?? s.function)")
            let times = stage.traced ? BufferTimes() : nil
            let left = try await Run.encode(stage.functions[function(s)]!, stage.stream, inputs: inputs, outputs: outs, mark: mark, times: times)
            guard left.isEmpty else { throw Failure("\(graph.name) \(s.function): outputs no view holds, \(left.keys.sorted())") }
            let n = stage.plan.declaration.functions[function(s)]?.flops ?? 0, at = DispatchTime.now().uptimeNanoseconds
            let done = stage.stream.done(flops: n, mark: mark)
            last = done
            if ran.first == nil {
                ran.first = at
                Stages.tell(.calling(stage: stage.plan.declaration.name))
            }
            ran.flops += n
            ran.called[function(s), default: 0] += 1
            if stage.traced {
                ran.calls.append(Stages.Called(kind: s.call != nil ? .fixed : .edge, step: s.function, group: 0, place: 1, flops: n, times: times))
            }
            marks[s.function, default: []].append(done)
            if outs.contains(where: { $0.1.offset % Arena.page != 0 }) { await settled() }
            // A slot of the ring is read again once given back: what reads it done first; a kept group at once.
            if let held {
                if held.use != nil { await settled() }
                stage.release(held)
            }
            // A run's second call done: what Core AI holds read (`Stage.signal`), at every run until the stage keeps
            // — never given, a program run again read every group through the ring at
            // every run (8 runs of 24 groups: 2.30 s against 1.55 with the groups kept).
            if s.call != nil {
                called += 1
                if called == 2 && !stage.keeps {
                    await settled()
                    stage.signal()
                }
            }
            if let call = s.call, taps.contains(call), let o = s.writes.first, let t = types[o] {
                await settled()
                out[call] = Self.read(stage.pointer(tensor(storage[o]!)), count: try t.shape(sizes).reduce(1, *), try Self.element(t.element))
            }
        }
        await Run.finish(stage.stream)
        if let end = await last?.value { ran.end = end }
        if held.isEmpty { await ran.tell(stage.plan.declaration.name, stage.plan.declaration.functions) } else { stage.ran = ran }
        for (name, v) in outputs where !held.contains(name) {
            let t = types[v]!, count = try t.shape(sizes).reduce(1, *)
            out[name] = Self.read(stage.pointer(tensor(storage[v]!)), count: count, try Self.element(t.element))
        }
        return out
    }

    /// **The rows of a weight by an input's indices**, read from the file in the weight's type: bf16 as it lies, f32 as it
    /// lies or rounded once to bf16. An index met again is copied from its first row (`eachOnce`).
    func gather(_ g: (value: String, weight: String, ids: String), given: [String: HostTensor], files: [SafeTensors],
                into p: UnsafeMutableRawPointer) throws {
        let key = try file(g.weight), w = try weight(g.weight), e = try Self.element(w.element), width = try w.shape([:]).last!
        guard let ids = (given[g.ids] ?? indices[g.ids])?.ints else { throw Failure("\(graph.name): no input \(g.ids)") }
        guard let (file, t) = files.lazy.compactMap({ f in f.tensors[key].map { (f, $0) } }).first else { throw Failure("\(graph.name): no file holds \(key)") }
        if let bad = ids.first(where: { !(0..<t.shape[0]).contains($0) }) { throw Failure("\(graph.name): an index \(bad) past \(key)'s \(t.shape[0]) rows") }
        switch (t.dtype, e) {
        case ("BF16", .bf16), ("F32", .f32):
            let row = width * Self.size(e)
            try Self.eachOnce(ids, row: row, into: p) { id, into in try file.read(t, at: id * row, count: row, into: into) }
        case ("F32", .bf16):
            var raw = [Float](repeating: 0, count: width)
            try Self.eachOnce(ids, row: width * Self.size(e), into: p) { id, into in
                try raw.withUnsafeMutableBytes { try file.read(t, at: id * width * 4, count: width * 4, into: $0.baseAddress!) }
                let out = into.assumingMemoryBound(to: UInt16.self)
                for c in 0..<width { out[c] = BFloat16Bits.rounded(raw[c]) }
            }
        case ("I8", .bf16), ("I8", .f32):
            // Codes times their row's scale, in f32; rotated, each group of 256 times R = H / 16 (symmetric); rounded once.
            let module = String(key.dropLast(".weight".count)), rotated = codes[g.weight] ?? false
            let st = try Weights.scales(module, in: file, out: t.shape[0]), size = st.dtype == "F32" ? 4 : 2
            var q = [Int8](repeating: 0, count: width), row = [Float](repeating: 0, count: width), out = row
            try Self.eachOnce(ids, row: width * Self.size(e), into: p) { id, into in
                try q.withUnsafeMutableBytes { try file.read(t, at: id * width, count: width, into: $0.baseAddress!) }
                // The row's scale alone: a column holds one for every row of the weight, a hundred thousand and more, and a step may ask for one.
                var bits: UInt32 = 0
                try withUnsafeMutableBytes(of: &bits) { try file.read(st, at: id * size, count: size, into: $0.baseAddress! + (4 - size)) }
                let scale = Float(bitPattern: bits)
                for c in 0..<width { row[c] = Float(q[c]) * scale }
                if rotated { Self.turn(row, into: &out) } else { out = row }
                try Self.write(out.map(Double.init), e, into: into)
            }
        default: throw Failure("\(graph.name): \(key) in \(t.dtype), its rows read as \(e)")
        }
    }

    /// ConvRot's H₂₅₆ in f32, made once a process.
    private static let hadamard = Aicode.convrotMatrix().entries.map(Float.init)

    /// **`row` times R = H / 16**, by groups of 256, into `out`: each output the sum of its 256 products in the inputs' order,
    /// one input at a time over its row of H, so that the additions of a group run side by side.
    static func turn(_ row: [Float], into out: inout [Float]) {
        let group = Aicode.rotationGroup
        precondition(row.count == out.count && row.count % group == 0, "a row of \(row.count) turned into \(out.count)")
        row.withUnsafeBufferPointer { row in hadamard.withUnsafeBufferPointer { h in out.withUnsafeMutableBufferPointer { out in
            for g in stride(from: 0, to: row.count, by: group) {
                for j in 0..<group { out[g + j] = 0 }
                for i in 0..<group {
                    let x = row[g + i]
                    for j in 0..<group { out[g + j] += x * h[i * group + j] }
                }
                for j in 0..<group { out[g + j] /= 16 }
            }
        } } }
    }

    /// **The row of `row` bytes of each of `ids`**, in their order from `p`: `make` called once an index, at its first
    /// place, its bytes copied to the others. A sequence with a picture says one index at each of the picture's rows, and a
    /// row of rotated codes costs 256 products a value.
    static func eachOnce(_ ids: [Int], row: Int, into p: UnsafeMutableRawPointer, _ make: (Int, UnsafeMutableRawPointer) throws -> Void) rethrows {
        var first: [Int: Int] = [:]
        for (r, id) in ids.enumerated() {
            if let f = first[id] { (p + r * row).copyMemory(from: p + f * row, byteCount: row); continue }
            try make(id, p + r * row)
            first[id] = r
        }
    }

    func view(_ stage: Stage, _ v: String) throws -> View {
        guard let t = types[v], let at = storage[v] else { throw Failure("\(graph.name): \(v) has no tensor") }
        return stage.view(tensor(at), try t.shape(sizes), Block.scalar(try Self.element(t.element)))
    }
}
