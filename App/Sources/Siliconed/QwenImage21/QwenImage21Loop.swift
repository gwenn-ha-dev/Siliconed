import CoreAI
import Foundation
import Metal
import SiliCore

/// **Qwen-Image-2.1's DiT and its loop**: its 32 layers and its edges in Flow steps (`QwenImage21Block`), declared to the
/// engine as a block (`Block`: its stage under memmax, its calls bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a render     timestep(0) · embed-prefix · layers ×32 on the prefix's rows: each layer's keys and values
///                       of the prefix kept (`<layer>.kp`, `<layer>.vp`)
///     an evaluation     timestep(t) · embed-target · layers ×32 on the target's rows, each reading the layer's
///                       prefix keys beside the target's · final
///
/// **The prefix is computed once** (the reference's K/V cache): its rows see neither the target nor the time — they are
/// modulated by t = 0 and the attention is block-causal, the target last —, so what they give each layer's attention
/// is the same at every step. The prefix's last layer computes its keys only (its output reaches nothing: `run`'s
/// `until`), unless someone observes the passes (`observe`).
///
/// **Two passes over one block**: the prefix's (its keys and values written into the layer's own, its modulation of
/// t = 0, its block-causal mask) and the target's (its keys and values `kt`, `vt`, its modulation, its RoPE rows past the
/// prefix's, every real key visible) — the same functions, bound to other tensors.
///
/// **The rows**: the prefix's real rows `P` within a palier of 256 keys (no prompt within it asks for a new shape), the
/// target's `S = h·w` within a multiple of 64; each pass is the engine's calls over its rows. The rows past the real ones
/// are computed and masked as keys (−10⁴). The residual stream is two buffers in turn, the steps' values: their element
/// and their factors the engine's, in the GPU's format it fixed for the render (`Arithmetic.format`). The CPU writes and
/// reads values through the engine (`Block.write`, `values`).
///
/// **With the Neural Engine on**, the ANE takes units of the target's first rows (`Block.Share`: a control's rows, or
/// found in flight), f16 under the guard beside a GPU in either format; the prefix's pass is the GPU's.
///
/// **Under a LoRA**: the factors of every product it adapts in the stage's tensors, in the layers' element, `<product>_down`,
/// `_up` outside the layers, `<layer>.<product>_…` in them, written once the stage is opened (`LoRAStack.write`).
package final class QwenImage21Loop {
    package struct Geometry: Sendable {
        package let sequence: QwenImage21DiT.Sequence
        /// The prefix's real rows and its keys; the target's and its keys.
        package let prefix, prefixKeys, target, targetKeys: Int
        package var keys: Int { prefixKeys + targetKeys }
        /// The stream's rows, either pass's.
        package var rows: Int { max(prefixKeys, targetKeys) }

        package static let palier = 256, unit = 64

        package init(_ s: QwenImage21DiT.Sequence) {
            sequence = s
            prefix = s.prefixRows
            prefixKeys = (prefix + Self.palier - 1) / Self.palier * Self.palier
            target = s.targetRows
            targetKeys = (target + Self.unit - 1) / Self.unit * Self.unit
        }
    }

    package enum Pass: Sendable { case prefix, target }

    static let d = c.dim, hd = c.headDim, heads = c.heads
    static let context = QwenImage21DiT.Config.published.context, channels = QwenImage21DiT.Config.published.channels
    /// The layers' groups, `layers` of them, and the order the loop uses them in (the prefix's pass once, then every evaluation's).
    static func groups(_ layers: Int) -> [String] { (0..<layers).map { "layer.\($0)" } }
    /// The DiT's depth, its file's (`MapWeights.depth`: 32 in the published model, more in a deeper fine-tune).
    static func layers(_ file: SafeTensors) -> Int { MapWeights.depth(file, stack: "transformer_blocks", tensor: "attn.to_q.weight") }

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// Its layers' groups, in order (`groups(_:)`).
    let groups: [String]
    /// The LoRAs' ranks the functions were built at; none without a LoRA.
    let ranks: Ranks
    var stage: SiliCore.Stage { block.stage }
    private var prompted = false
    /// Called after each pass's embedding (`-1`) and after each of its layers, the stream readable (`streamRows`); when
    /// set, the prefix's last layer is computed whole.
    package var observe: ((Pass, Int) async throws -> Void)?

    // MARK: - What the DiT needs

    /// The prefix's modulation rows, of t = 0: `scale1`, `gate1`, `scale2`, `gate2` bound to tensors of their own.
    private static let prefixGains: [String: Block.Bind] = Dictionary(uniqueKeysWithValues: QwenImage21Block.gains.map { ($0, .tensor(QwenImage21Block.prefix($0))) })

    /// **The factors' tensors** in the layers' element: the outer products', each layer's under its group
    /// (`<layer>.<product>_down`).
    static func lowRankTensors(_ ranks: Ranks, element: NDArray.ScalarType, layers: Int) -> [SiliCore.Stage.Tensor] {
        guard !ranks.isEmpty else { return [] }
        let groups = Self.groups(layers)
        return LoRAStack.tensors(Self.outerLoRA(), ranks: ranks, element: element)
            + (0..<layers).flatMap { LoRAStack.tensors(Self.layerLoRA($0), ranks: ranks, element: element, prefix: groups[$0] + ".") }
    }

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps: the stream, the layer's prefix keys and values a pair per group at the prefix's rows, the target's at its
    /// own, each pass's mask; each pass's RoPE tables), its tensors (the steps' values: the time's, the modulation's rows of
    /// either pass, the final scale; the loop's in f32), the edges' weights resident, a group a layer — used by the
    /// prefix's pass once, then by every evaluation —, one form of Flow steps and the edges (`QwenImage21Block`) in the
    /// GPU's format the engine fixed (`Arithmetic.format`), its two passes. `tapped`: the head's norm kept beside the
    /// velocity, for the check. `layers`: the file's (`layers(_:)`).
    static func declaration(_ g: Geometry, _ arithmetic: Arithmetic, layers: Int, ranks: Ranks = [:], tapped: Bool = false) -> Block.Declaration {
        let groups = Self.groups(layers)
        let (w, k, pk, tk) = (Self.d, g.keys, g.prefixKeys, g.targetKeys)
        var n = Block.Declaration("Qwen-Image-2.1's DiT (\(arithmetic), \(g.target) rows, \(pk) prefix keys)", rows: g.rows)
        n.emission = arithmetic.format.emission
        n.perRow = [.values("x", width: w, next: "y")] + ["qh", "kh", "vh", "q", "o", "mid"].map { .values($0, width: w) }
            + ["kt", "vt"].map { .values($0, width: w, rows: tk) } + groups.flatMap { l in ["kp", "vp"].map { .values("\(l).\($0)", width: w, rows: pk) } }
            + [("mask", pk), ("mask-target", tk)].map { .values($0.0, width: k, rows: $0.1) }
            + [("cos", pk), ("sin", pk), ("cos_t", tk), ("sin_t", tk)].map { Block.Rows($0.0, width: hd / 2, .float32, rows: $0.1) }
        // Either pass's modulation rows, a tensor each (the ANE reads them so).
        let gains = QwenImage21Block.gains + QwenImage21Block.gains.map(QwenImage21Block.prefix)
        let values = [("temb", w), ("temb0", w), ("mod", 4 * w), ("mod0", 4 * w), ("final_scale", w)] + gains.map { ($0, w) }
        n.tensors = values.map { SiliCore.Stage.Tensor.values($0.0, count: $0.1) }
            + [("t_freq", 256 * 4), ("text", pk * context * 4), ("references", pk * channels * 4), ("tokens", tk * channels * 4)].map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) }
            + [SiliCore.Stage.Tensor("velocity", bytes: tk * channels * 4, .apart)]
            + (tapped ? [SiliCore.Stage.Tensor("normed", bytes: tk * w * 4, .apart)] : [])
            + lowRankTensors(ranks, element: arithmetic.element, layers: layers)
        n.residents = Self.others()
        n.groups = groups.enumerated().map { Block.Group($1, form: "layer", weights: Self.layer($0)) }
        (n.once, n.cycle) = (groups, groups)
        n.forms = [Block.Form("layer", steps: QwenImage21Block.steps(prefix: pk, target: tk))]
        let prefixPass: [String: Block.Bind] = ["k": .rows("kp"), "v": .rows("vp")]
        let targetPass: [String: Block.Bind] = ["k": .rows("kt"), "v": .rows("vt"), "cos": .rows("cos_t"), "sin": .rows("sin_t"), "mask": .rows("mask-target")]
        n.passes = [Block.Pass("prefix", rows: 0..<g.prefix, limit: pk, bind: prefixPass.merging(prefixGains) { a, _ in a }),
                    Block.Pass("target", rows: 0..<g.target, shareable: 0..<g.target, limit: tk, bind: targetPass)]
        n.flowEdges = QwenImage21Block.edges(prefix: pk, target: tk, tapped: tapped)
        return n
    }

    // MARK: - Opening

    /// **The DiT of the file at `map` for `sequence`, under B**, in the GPU's format the engine fixes for the map, the
    /// ANE's share under the Neural Engine switch (`Arithmetic.block`), opened from what `admit` judged (judged here where
    /// nothing was). Under `loras`, their factors written before the first call.
    package static func open(map: String, sequence: QwenImage21DiT.Sequence, loras: LoRAStack = .none, tapped: Bool = false,
                             budget: Int = MemoryBudget.machineCeiling(), pending: Int = 0,
                             admitted: Arithmetic.Admitted? = nil) async throws -> QwenImage21Loop {
        let g = Geometry(sequence), layers = Self.layers(try Self.file(map)), ranks = Self.ranks(loras, layers: layers)
        let judged: Arithmetic.Admitted
        if let admitted { judged = admitted } else { judged = try await admit(map: map, sequence: sequence, loras: loras, tapped: tapped, budget: budget, pending: pending) }
        let (block, arithmetic) = try await Arithmetic.block(judged, pending: pending)
        let loop = QwenImage21Loop(block, g, arithmetic, layers: layers, ranks: ranks)
        try loop.write(loras)
        return loop
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    package static func admit(map: String, sequence: QwenImage21DiT.Sequence, loras: LoRAStack = .none, tapped: Bool = false,
                              budget: Int = MemoryBudget.machineCeiling(), pending: Int = 0) async throws -> Arithmetic.Admitted {
        let file = try Self.file(map), g = Geometry(sequence), layers = Self.layers(file), ranks = Self.ranks(loras, layers: layers)
        return try await Arithmetic.admit(file: file, codes: marker, budget: budget, pending: pending) { declaration(g, $0, layers: layers, ranks: ranks, tapped: tapped) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    package static func prepare(map: String, sequence: QwenImage21DiT.Sequence, loras: LoRAStack = .none,
                                budget: Int = MemoryBudget.machineCeiling()) throws -> [Preparation] {
        let file = try Self.file(map), g = Geometry(sequence), layers = Self.layers(file), ranks = Self.ranks(loras, layers: layers)
        return try Arithmetic.prepare(file: file, codes: marker, budget: budget) { declaration(g, $0, layers: layers, ranks: ranks, tapped: false) }
    }

    /// The product whose element says the Compact (`Arithmetic.codes`).
    private static let marker = "transformer_blocks.0.attn.to_q.weight"

    /// The DiT's file in the map, its products of an element the DiT reads.
    private static func file(_ map: String) throws -> SafeTensors {
        let file = try MapWeights.dit(map, marker: "img_in.weight")
        guard let probe = file.tensors[marker] else { throw ProgramError("\(map): not Qwen-Image-2.1's DiT") }
        guard ["I8", "BF16", "F32"].contains(probe.dtype) else {
            throw ProgramError("\(map): its products are \(probe.dtype), which the DiT does not read")
        }
        return file
    }

    private init(_ block: Block, _ g: Geometry, _ arithmetic: Arithmetic, layers: Int, ranks: Ranks) {
        (self.block, self.g, self.arithmetic, self.ranks) = (block, g, arithmetic, ranks)
        groups = Self.groups(layers)
    }

    /// The factors of `loras` into their tensors (`LoRAStack.write`), each layer's under its group.
    private func write(_ loras: LoRAStack) throws {
        guard !ranks.isEmpty else { return }
        try loras.write(Self.outerLoRA(), on: .qwenImage21, ranks: ranks, element: arithmetic.element) { stage.pointer($0) }
        for i in groups.indices {
            try loras.write(Self.layerLoRA(i), on: .qwenImage21, ranks: ranks, element: arithmetic.element, prefix: groups[i] + ".") { stage.pointer($0) }
        }
    }

    // MARK: - The passes

    /// **Once a render**: the prefix's tables and masks, its rows embedded — `text` the encoder's text rows in order
    /// `[textRows, 4096]`, `references` each reference's tokens `[R, 64]` —, then the 32 layers over them, each layer's
    /// keys and values kept.
    package func prompt(text: [Float], references: [Float]) async throws {
        precondition(!prompted, "one prompt a loop")
        prompted = true
        let s = g.sequence, (pk, tk) = (g.prefixKeys, g.targetKeys)
        precondition(text.count == s.textRows * Self.context && references.count == s.referenceRows * Self.channels)
        // Each row's input on its side, zero on the other (`embed-prefix` sums them).
        let t = await block.pointer("text").assumingMemoryBound(to: Float.self), r = await block.pointer("references").assumingMemoryBound(to: Float.self)
        t.update(repeating: 0, count: pk * Self.context)
        r.update(repeating: 0, count: pk * Self.channels)
        var row = 0, textAt = 0, imageAt = 0
        for segment in s.prefix {
            for _ in 0..<segment.rows {
                if case .text = segment {
                    _ = text.withUnsafeBufferPointer { memcpy(t + row * Self.context, $0.baseAddress! + textAt * Self.context, Self.context * 4) }
                    textAt += 1
                } else {
                    _ = references.withUnsafeBufferPointer { memcpy(r + row * Self.channels, $0.baseAddress! + imageAt * Self.channels, Self.channels * 4) }
                    imageAt += 1
                }
                row += 1
            }
        }
        // RoPE: the sequence's angles, a pair's a column (`Aicode.Flow.Rotary.pairs`), the prefix's rows at keys [0, P), the
        // target's at [Pk, Pk + S) (its own tables from their row 0); the rows past them at angle 0.
        let rope = QwenImage21Transformer(sequence: s).rope(), half = Self.hd / 2
        let (cp, sp) = (await block.rows("cos").assumingMemoryBound(to: Float.self), await block.rows("sin").assumingMemoryBound(to: Float.self))
        let (ct, st) = (await block.rows("cos_t").assumingMemoryBound(to: Float.self), await block.rows("sin_t").assumingMemoryBound(to: Float.self))
        for key in 0..<pk { for j in 0..<half { cp[key * half + j] = 1; sp[key * half + j] = 0 } }
        for key in 0..<tk { for j in 0..<half { ct[key * half + j] = 1; st[key * half + j] = 0 } }
        for i in 0..<s.rows {
            let (cs, sn, key) = i < g.prefix ? (cp, sp, i) : (ct, st, i - g.prefix)
            for j in 0..<half { (cs[key * half + j], sn[key * half + j]) = (rope.cos[i * half + j], rope.sin[i * half + j]) }
        }
        // The masks, additive, a row each: a prefix row sees the keys up to itself in a text segment, those before its
        // picture's end in a picture; the target's rows every real key. The target's keys are zero while the prefix runs.
        let ends = s.segments.flatMap { seg in (seg.start..<seg.end).map { seg.isText ? $0 + 1 : seg.end } }
        await writeMask("mask", rows: pk) { i, key in key < self.g.prefix && key < (i < self.g.prefix ? ends[i] : self.g.prefix) }
        await writeMask("mask-target", rows: tk) { _, key in key < self.g.prefix || (key >= pk && key < pk + self.g.target) }

        try await timestep(0, prefix: true)
        try await block.call("embed-prefix")
        try await observe?(.prefix, -1)
        for i in groups.indices {
            // The last layer's output reaches nothing: its keys and values, the steps up to them.
            let keysOnly = i == groups.count - 1 && observe == nil
            try await block.run(groups[i], "prefix", until: keysOnly ? "heads" : nil)
            try await observe?(.prefix, i)
        }
    }

    /// **Mask `name`'s `rows`**, additive (−10⁴ where `visible` is false), through the engine (`Block.write`), by 256 rows:
    /// the whole mask as an array of f32 would be ten times its rows.
    private func writeMask(_ name: String, rows: Int, _ visible: (Int, Int) -> Bool) async {
        let k = g.keys
        for start in stride(from: 0, to: rows, by: 256) {
            let n = min(256, rows - start)
            var values = [Float](repeating: 0, count: n * k)
            for i in 0..<n { for key in 0..<k where !visible(start + i, key) { values[i * k + key] = -1e4 } }
            await block.write(name, from: start, values: values)
        }
    }

    /// What the timestep writes for the prefix: its gains, its temb and modulation, each into its own.
    private static let prefixTime: [String: Block.Bind] = prefixGains.merging(["temb": .tensor("temb0"), "mod": .tensor("mod0")]) { a, _ in a }

    /// The modulation's rows at `time` (the sampler's, in [0, 1], × 1000 in the sinusoid): the prefix's (`prefix`, t = 0)
    /// into its own (`prefixTime`), else the target's, and the final scale.
    private func timestep(_ time: Float, prefix: Bool) async throws {
        let frequencies = QwenImage21Transformer.timestepFrequencies(time), t = await block.pointer("t_freq").assumingMemoryBound(to: Float.self)
        for (i, v) in frequencies.enumerated() { t[i] = v }
        try await block.call("timestep", prefix ? Self.prefixTime : [:])
    }

    /// **One evaluation**: the latent `[64, h, w]` at the told `time` to the velocity `[64, h, w]` (`model_out`).
    package func evaluate(_ latent: [Float], time: Float) async throws -> [Float] {
        precondition(prompted, "the prefix first")
        let (s, c) = (g.target, Self.channels)
        precondition(latent.count == c * s)
        try await timestep(time, prefix: false)
        // `_pack_latents`: planes to tokens, row-major; the rows past them zero.
        let tokens = await block.pointer("tokens").assumingMemoryBound(to: Float.self)
        latent.withUnsafeBufferPointer { l in for t in 0..<s { for ch in 0..<c { tokens[t * c + ch] = l[ch * s + t] } } }
        try await block.call("embed-target")
        try await observe?(.target, -1)
        for i in groups.indices {
            try await block.run(groups[i], "target")
            try await observe?(.target, i)
        }
        try await block.call("final")
        let v = await block.pointer("velocity").assumingMemoryBound(to: Float.self)
        var out = [Float](repeating: 0, count: c * s)
        for t in 0..<s { for ch in 0..<c { out[ch * s + t] = v[t * c + ch] } }
        return out
    }

    // MARK: - What a check reads

    /// What the DiT is: its arithmetic, its plan under B, and the ANE's rows of the target.
    package var described: String {
        "\(arithmetic), " + block.stage.plan.line + (arithmetic.share == .gpu ? "" : "; the ANE the target's first \(block.units * block.unit) rows of \(g.target)")
    }

    /// The stream's rows `0 ..< n` as true values, `[n, 4096]` f32.
    package func streamRows(_ n: Int) async -> [Float] { await block.values("x", rows: 0..<n) }

    /// `count` values of tensor `name` of the steps' values (`temb`, `mod`, theirs of t = 0 `temb0`, `mod0`).
    package func values(_ name: String, count: Int) async -> [Float] { await block.values(tensor: name, count: count) }

    /// The head's norm of the target's first `count / 4096` rows, f32 (a tapped loop's).
    package func normed(count: Int) async -> [Float] {
        Array(UnsafeBufferPointer(start: await block.pointer("normed").assumingMemoryBound(to: Float.self), count: count))
    }
}
