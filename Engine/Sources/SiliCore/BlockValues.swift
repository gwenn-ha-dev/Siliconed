import CoreAI
import Foundation

/// **What the CPU reads and writes**: a tensor's bytes, rows copied, values widened to f32; the block closed.
extension Block {
    /// The bytes of tensor `name`, every call done.
    public func pointer(_ name: String) async -> UnsafeMutableRawPointer {
        await settled()
        return stage.pointer(name)
    }

    /// The bytes of per-row tensor `name` from row `row` (a stream's current buffer, or its other), every call done.
    public func rows(_ name: String, from row: Int = 0, next: Bool = false) async -> UnsafeMutableRawPointer {
        await plain(name)
        await settled()
        return stage.pointer(tensor(name, next: next)) + row * perRow[name]!.rowBytes
    }

    /// The bytes of a row of per-row tensor `name`.
    public func rowBytes(_ name: String) -> Int { perRow[name]!.rowBytes }

    /// **Rows `range` of per-row tensor `name` copied into per-row tensor `to` from its row `row`** (a stream's current
    /// buffer each, `to`'s other under `next`), every call done: rows a pass computed set where another pass reads them,
    /// rows the CPU set aside. Their factors with them: both have one, or neither.
    public func copy(_ name: String, rows range: Range<Int>, to: String, at row: Int, next: Bool = false) async {
        let (a, b) = (perRow[name]!, perRow[to]!)
        precondition((a.factor == nil) == (b.factor == nil), "\(name) to \(to): one has a factor, the other none")
        let (from, into) = Self.copied(a, rows: range, to: b, at: row, block: declaration.rows)
        await plain(name)
        await plain(to)
        await settled()
        memcpy(stage.pointer(tensor(to, next: next)) + into.lowerBound, stage.pointer(tensor(name, next: false)) + from.lowerBound, from.count)
        if let fa = a.factor, let fb = b.factor { await copy(fa, rows: range, to: fb, at: row, next: next) }
    }

    /// **Rows from `row` of per-row tensor `name` set to `values`** (true values, `width` a row), every call done: in its
    /// element, and where it has a factor as the guard holds rows — a row's largest brought under 2¹⁴ by its power of two
    /// (`RowExponent`, `ranged16`'s rule: the rows a function would have written itself).
    public func write(_ name: String, from row: Int = 0, values: [Float]) async {
        let r = perRow[name]!, n = values.count / r.width
        precondition(n * r.width == values.count && row + n <= r.rows ?? declaration.rows, "\(name): \(values.count) values from row \(row)")
        let base = await rows(name, from: row)
        guard let f = r.factor else {
            values.withUnsafeBufferPointer { Self.narrow($0, r.type, into: base) }
            return
        }
        let factors = await rows(f, from: row), ft = perRow[f]!.type
        for i in 0..<n {
            let (unit, factor) = RowExponent.split(values[(i * r.width)..<((i + 1) * r.width)], .ranged16)
            unit.withUnsafeBufferPointer { Self.narrow($0, r.type, into: base + i * r.rowBytes) }
            [factor].withUnsafeBufferPointer { Self.narrow($0, ft, into: factors + i * Layout.element(ft)) }
        }
    }

    /// **Tensor `name` of the steps' values set to `values`** (`Stage.Tensor.values`), in the element of the GPU's format
    /// the steps are emitted in, every call done.
    public func write(tensor name: String, values: [Float]) async {
        let e = valueElement(name, values.count)
        let base = await pointer(name)
        values.withUnsafeBufferPointer { Self.narrow($0, e, into: base) }
    }

    /// **`count` values of tensor `name` of the steps' values**, widened to f32, every call done.
    public func values(tensor name: String, count: Int) async -> [Float] {
        let e = valueElement(name, count)
        let base = await pointer(name)
        return (0..<count).map { Self.wide(base, e, $0) }
    }

    /// **Tensor `name` of the steps' values into `out`**, its first `out.count` values widened to f32, every call done.
    public func values(tensor name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let e = valueElement(name, out.count)
        let base = await pointer(name)
        for i in out.indices { out[i] = Self.wide(base, e, i) }
    }

    /// The element of tensor `name` of the steps' values, which holds `count` of them.
    private func valueElement(_ name: String, _ count: Int) -> NDArray.ScalarType {
        guard let t = declaration.tensors.first(where: { $0.name == name }), let held = t.values else { preconditionFailure("\(name): no tensor of the steps' values") }
        precondition(count <= held, "\(name): \(count) values of \(held)")
        return switch declaration.emission {
        case .plain(let e)?: Self.scalar(e)
        case .guarded?: .float16
        case nil: preconditionFailure("\(name): values and no emission")
        }
    }

    /// `values` written from `base` in `type`: f32, f16, or bf16 rounded to nearest even.
    static func narrow(_ values: UnsafeBufferPointer<Float>, _ type: NDArray.ScalarType, into base: UnsafeMutableRawPointer) {
        switch type {
        case .float32: base.copyMemory(from: values.baseAddress!, byteCount: values.count * 4)
        case .float16: let p = base.assumingMemoryBound(to: Float16.self); for i in values.indices { p[i] = Float16(values[i]) }
        case .bfloat16: let p = base.assumingMemoryBound(to: UInt16.self); for i in values.indices { p[i] = BFloat16Bits.rounded(values[i]) }
        default: preconditionFailure("values written in \(type)")
        }
    }

    /// Value `i` from `p` in `type`, widened to f32.
    static func wide(_ p: UnsafeMutableRawPointer, _ type: NDArray.ScalarType, _ i: Int) -> Float {
        switch type {
        case .float32: p.assumingMemoryBound(to: Float.self)[i]
        case .float16: Float(p.assumingMemoryBound(to: Float16.self)[i])
        default: Float(bitPattern: UInt32(p.assumingMemoryBound(to: UInt16.self)[i]) << 16)
        }
    }

    /// The bytes a `copy` reads and writes: rows of the same width and type, within both tensors' rows.
    static func copied(_ a: Rows, rows range: Range<Int>, to b: Rows, at row: Int, block: Int) -> (from: Range<Int>, into: Range<Int>) {
        precondition(a.width == b.width && a.type == b.type, "\(a.name) to \(b.name): rows of another width or type")
        precondition(range.lowerBound >= 0 && range.upperBound <= a.rows ?? block && row >= 0 && row + range.count <= b.rows ?? block,
                     "\(a.name) \(range) to \(b.name) at \(row): past their rows")
        let n = range.count * a.rowBytes
        return (range.lowerBound * a.rowBytes ..< range.lowerBound * a.rowBytes + n, row * b.rowBytes ..< row * b.rowBytes + n)
    }

    /// **Rows `range` of per-row tensor `name` as true values**, in f32: its elements widened, times its factor's.
    public func values(_ name: String, rows range: Range<Int>) async -> [Float] {
        var out = [Float](repeating: 0, count: range.count * perRow[name]!.width)
        await values(name, rows: range, into: &out)
        return out
    }

    /// The same into `out`, `range.count · width` values: storage its client made before the stage was planned, so that
    /// its floor counts it (made while the stage lives, it is read as Core AI's share).
    public func values(_ name: String, rows range: Range<Int>, into out: inout [Float]) async {
        let (base, factor) = await sources(name, range, count: out.count)
        out.withUnsafeMutableBufferPointer { widen(name, base, factor, into: $0) }
    }

    /// The same into a buffer (a check's, part of one).
    public func values(_ name: String, rows range: Range<Int>, into out: UnsafeMutableBufferPointer<Float>) async {
        let (base, factor) = await sources(name, range, count: out.count)
        widen(name, base, factor, into: out)
    }

    /// The bytes of `range`'s rows of `name` and of its factor's, read into `count` values.
    private func sources(_ name: String, _ range: Range<Int>, count: Int) async -> (UnsafeMutableRawPointer, UnsafeMutableRawPointer?) {
        precondition(count == range.count * perRow[name]!.width, "\(name): \(range.count) rows into \(count) values")
        let base = await rows(name, from: range.lowerBound)
        guard let f = perRow[name]!.factor else { return (base, nil) }
        return (base, await rows(f, from: range.lowerBound))
    }

    private func widen(_ name: String, _ base: UnsafeMutableRawPointer, _ factor: UnsafeMutableRawPointer?, into out: UnsafeMutableBufferPointer<Float>) {
        let r = perRow[name]!
        let ft = r.factor.map { perRow[$0]!.type }
        for i in 0..<out.count { out[i] = Self.wide(base, r.type, i) * (factor.map { Self.wide($0, ft!, i / r.width) } ?? 1) }
    }

    /// **Its first call**, at `at`: the span of its work starts there, and its stage says it runs (`Stages.Event.calling`).
    func began(_ at: UInt64) {
        firstCall = at
        Stages.tell(.calling(stage: stage.plan.declaration.name))
    }

    /// Everything let go, no wait (`Stage.close`): the functions the block loaded itself first.
    @discardableResult
    public func close() async -> Stage.Settled {
        // A copy prepared ahead writes into the arena: done, or its wait for the ring's next use given up, first.
        stage.stopPeeking()
        await marker().value
        finish()
        return await stage.close()
    }

    /// **What the block keeps and tells at its end**, its functions let go; twice, nothing kept or told twice.
    func finish() {
        let end = DispatchTime.now().uptimeNanoseconds
        // A run that ended on its measured cycle at 0 rows: decided here, the next opening at the share kept.
        if case .measured(let rows, let seconds) = zero, let b = begun {
            _ = zeroMeasured(at: Double(end &- b.at) * 1e-9 - (b.moved ?? 0) - (b.climbed ?? 0), share: rows, seconds)
        }
        cycled(until: end)
        if traced { toldLast() }
        keepMeasured()
        // Told once: a client may close twice.
        if let first = firstCall, worked.ane + worked.gpu > 0 {
            let last = max(lastEnd, first)
            Stages.tell(.work(Stages.Work(stage: stage.plan.declaration.name, flops: worked, seconds: Double(last - first) / 1e9, end: last)))
            firstCall = nil
        }
        functions = [:]
    }
}
