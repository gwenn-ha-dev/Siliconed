import CoreAI
import Foundation

/// **The forms' steps, written in Flow**: their modules made by the engine at the block's
/// opening, each body emitted by `Aicode.Flow` over the arguments as the block binds them.
extension Block {
    /// **`d`, its forms' modules made**: each step's function the module of its body (`Aicode.Flow.module`) at the
    /// build's rows, in `d.emission` for the GPU and under the guard on its copy of the codes for the ANE, its arguments
    /// told by the views' own resolution (`Resolver`), so that what a body reads is what the block binds:
    ///
    ///     a per-row tensor   its width, element and rows (where the step reads it whole, all of its own, or of the
    ///                        block's those its form reaches, `Declaration.reach`), its factor's name
    ///                        (its other buffer's, for a stream's other buffer)
    ///     a weight           as its recipe lays it (`Weights.layout`)
    ///     a tensor           its bytes (a row of it: the whole tensor's)
    ///
    /// A form's arguments are told by its first group and the first pass that serves it: its groups' weights are laid
    /// alike, and a pass binds nothing a Flow form reads differently.
    static func flowing(_ declared: Declaration, files: [SafeTensors]) throws -> Declaration {
        guard !declared.forms.isEmpty || !declared.flowEdges.isEmpty else {
            if declared.perRow.contains(where: \.values) || declared.tensors.contains(where: { $0.values != nil }) || (declared.residents + declared.groups.flatMap { $0.weights + $0.held }).contains(where: { $0.recipe == .used }) {
                throw Failure("\(declared.name): values and weights the Flow steps tell, and no form of Flow steps")
            }
            return declared
        }
        guard let emission = declared.emission else { throw Failure("\(declared.name): forms of Flow steps and no emission declared") }
        var d = try told(declared, emission: emission, files: files)
        // The ANE beside a plain GPU: its side what the guard tells of the same steps, its weights its own where they differ
        // — where the engine tells them: the per-row tensors in the GPU's element the steps' values.
        if case .plain(let e) = emission, d.used.contains(where: \.shared),
           !declared.perRow.contains(where: { !$0.values && Aicode.Flow.scalarElement($0.type) == e }),
           let b = try beside(d, try told(declared, emission: .guarded(neural: false), files: files), files: files) {
            d = b
        }
        let (neuralNames, neuralCopies, neuralFactors) = (d.neuralNames, d.neuralCopies, d.neuralFactors)
        var weights: [String: [String: Aicode.Flow.Argument]] = [:], names: [String: Set<String>] = [:], held: [String: Set<String>] = [:]
        func laid(_ entries: [Weights.Entry], prefix: String = "") throws -> [String: Aicode.Flow.Argument] {
            var all: [String: Aicode.Flow.Argument] = [:]
            for (file, es) in try Stage.byFile(entries, files) {
                for e in es {
                    for slot in try Weights.layout([e], in: file) {
                        all[prefix + slot.name] = argument(slot)
                    }
                }
            }
            return all
        }
        weights[""] = try laid(d.residents)
        names[""] = Set(weights[""]!.keys)
        for g in d.groups {
            let own = try laid(g.weights), kept = try laid(g.held, prefix: g.name + ".")
            names[g.name] = Set(own.keys)
            if !g.held.isEmpty { held[g.name] = Set(kept.keys.map { String($0.dropFirst(g.name.count + 1)) }) }
            weights[g.name] = own.merging(kept) { a, _ in a }
        }
        let resolver = Resolver(d, forms: Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) }), weights: names, held: held)
        let tensors = Dictionary(uniqueKeysWithValues: d.tensors.map { ($0.name, $0.bytes) }), rows = d.rows, laidOut = weights

        // What a form of two ranges reads past its frontier, laid as what its functions are written for: the first range's.
        for form in d.forms where !form.beyond.isEmpty {
            for g in d.groups where g.forms.contains(form.name) {
                // A target the ANE's side alone reads (`beside`) has no second.
                for (w, lies) in weights[g.name]! where weights[g.name]![form.beyond(w)].map({ $0 != lies }) ?? false {
                    throw Failure("\(d.name): \(g.name).\(form.beyond(w)) laid otherwise than \(w), which the same function reads on other rows")
                }
                for (name, bytes) in tensors where name.hasPrefix(g.name + ".") {
                    let own = String(name.dropFirst(g.name.count + 1)), other = form.beyond(own)
                    guard other == own || tensors["\(g.name).\(other)"] == bytes else {
                        throw Failure("\(d.name): \(g.name).\(other) of other bytes than \(own), which the same function reads on other rows")
                    }
                }
            }
        }

        var flowing = d
        for (i, form) in d.forms.enumerated() {
            guard let group = d.groups.first(where: { $0.forms.contains(form.name) })?.narrowed(to: form.name) else { continue }
            let pass = d.passes.first { $0.serves(form) }, reach = d.reach(form)
            var contexts: [String: Aicode.Flow.Context] = [:]
            for step in form.steps {
                contexts[step.name] = Aicode.Flow.Context { name, use in
                    switch resolver.resolved(name, input: use.input, group: group, pass: pass, step: step, call: [:]) {
                    case .rows(let t, let next, let whole)?:
                        guard let r = resolver.perRow[t] else { return nil }
                        let factor = r.factor.map { f in next ? resolver.perRow[f]?.next ?? f : f }
                        return .rows(width: r.width, element: Aicode.Flow.scalarElement(r.type), count: r.rows ?? reach, whole: whole, factor: factor)
                    case .tensor(let t, _)?: return tensors[t].map { .tensor(bytes: $0) }
                    case .weight(let w)?: return laidOut[group.name]?[w] ?? laidOut[""]?[w]
                    case nil: return nil
                    }
                }
            }
            let steps = Dictionary(uniqueKeysWithValues: form.steps.map { ($0.name, $0) })
            var neural = contexts, beside: (@Sendable (String, Build.Beside) -> Aicode.Flow.Context)? = nil
            if d.beside {
                let perRow = resolver.perRow
                /// A mixed tensor's factor on the ANE's rows, its stream's other buffer's where it is read so.
                @Sendable func factor(_ r: Rows, next: Bool) -> String? { r.neuralFactor.map { f in next ? perRow[f]?.next ?? f : f } }
                for step in form.steps where step.unit == .either {
                    let gpu = contexts[step.name]!
                    neural[step.name] = Aicode.Flow.Context { name, use in
                        switch resolver.resolved(name, input: use.input, group: group, pass: pass, step: step, call: [:]) {
                        case .rows(let t, let next, let whole)?:
                            guard let r = perRow[t], r.mixed else { return gpu.argument(name, use) }
                            return .rows(width: r.width, element: .f16, count: r.rows ?? reach, whole: whole, factor: factor(r, next: next))
                        case .tensor(let t, _)?:
                            guard case .plain(let lies) = emission else { return gpu.argument(name, use) }
                            // A low-rank factor, from the ANE's copy in f16.
                            if neuralFactors.contains(t) { return tensors[t].map { .tensor(bytes: $0 / lies.size * Aicode.Element.f16.size) } }
                            return tensors[t].map { .tensor(bytes: $0, lies: lies) }
                        case .weight(let w)? where neuralCopies[form.name]?.contains(w) == true:
                            guard case .weight(let shape, _)? = gpu.argument(name, use) else { return nil }
                            return .weight(shape: shape, element: .f16)
                        case .weight(let w)?:
                            return neuralNames[w].flatMap { laidOut[group.name]?[$0] ?? laidOut[""]?[$0] } ?? gpu.argument(name, use)
                        default:
                            return gpu.argument(name, use)
                        }
                    }
                }
                beside = { [contexts] name, b in
                    let gpu = contexts[name]!, step = steps[name]!
                    return Aicode.Flow.Context(gpu.argument) { arg in
                        guard case .rows(let t, _, _)? = resolver.resolved(arg, input: true, group: group, pass: pass, step: step, call: [:]),
                              let r = perRow[t], r.mixed else { return nil }
                        return Aicode.Flow.Beside(rows: b.rows, whole: b.whole, factored: r.neuralFactor != nil)
                    }
                }
            }
            flowing.forms[i].contexts = contexts
            flowing.forms[i].beside = beside
            flowing.forms[i].module = { [contexts, neural, beside] name, build in
                guard let body = steps[name]?.body else { preconditionFailure("\(form.name): no Flow step \(name)") }
                let context = build.neural ? neural[name]! : build.beside.flatMap { b in beside?(name, b) } ?? contexts[name]!
                return try Aicode.Flow.module(rows: build.rows, emission: build.neural ? .guarded(neural: true) : emission,
                                              tapped: build.tapped, context: context) { try body($0) }
            }
        }
        // The edges: the GPU's, in its format, the stream in it (`call` converts what the ANE held first).
        for edge in d.flowEdges {
            guard flowing.edges[edge.name] == nil else { throw Failure("\(d.name): edge \(edge.name) twice") }
            let group = edge.form.flatMap { f in d.groups.first { $0.forms.contains(f) }?.narrowed(to: f) }
            let context = Aicode.Flow.Context { name, use in
                switch resolver.resolved(name, input: use.input, group: group, pass: nil, step: nil, call: edge.bind) {
                case .rows(let t, let next, let whole)?:
                    guard let r = resolver.perRow[t] else { return nil }
                    let factor = r.factor.map { f in next ? resolver.perRow[f]?.next ?? f : f }
                    return .rows(width: r.width, element: Aicode.Flow.scalarElement(r.type), count: r.rows ?? rows, whole: whole, factor: factor)
                case .tensor(let t, _)?: return tensors[t].map { .tensor(bytes: $0) }
                case .weight(let w)?: return group.flatMap { laidOut[$0.name]?[w] } ?? laidOut[""]?[w]
                case nil: return nil
                }
            }
            flowing.edges[edge.name] = { build in
                try Aicode.Flow.module(rows: edge.rows, emission: emission, tapped: build.tapped, context: context) { try edge.body($0) }
            }
        }
        return flowing
    }

    /// **The ANE's side beside a plain GPU** (`Declaration.beside`): `gpu` told in the plain emission, `ane` the same
    /// steps told under the guard. Each per-row tensor a step of either unit reads or writes mixed, its ANE's rows under
    /// the factor the guard tells (its factor a tensor of its own); each weight whose recipe the guard tells otherwise —
    /// a gain in f16 — read beside the GPU's as `ane.<name>` (`neuralNames`), a target the guard alone tells added; a float product, bf16
    /// `[in, out]` on the GPU, from the ANE's copy in f16 (`neuralCopies`); a low-rank path's factors the same
    /// (`neuralFactors`). Nil where the ANE would read bf16.
    static func beside(_ gpu: Declaration, _ ane: Declaration, files: [SafeTensors]) throws -> Declaration? {
        // The ANE's side takes what the ANE reads alone — the weights its steps read, form by form, their targets —: an
        // edge's weights and those of the GPU's steps keep the GPU's recipe, told once.
        func neural(_ e: Weights.Entry, form: String = "") -> Bool {
            let read = ane.neuralWeights[form] ?? []
            if case .target(let products) = e.recipe { return products.contains { read.contains($0) } }
            return read.contains(e.name)
        }
        // A low-rank path's factors (`<product>_down`, `_up`), bf16 on the GPU and balanced for f16 by `LowRank.write`:
        // the ANE reads them from its copy in f16, a block's at a time.
        let names = Set(gpu.tensors.map(\.name))
        let factors = names.filter { n in
            n.hasSuffix("_down") && names.contains(String(n.dropLast(5)) + "_up") || n.hasSuffix("_up") && names.contains(String(n.dropLast(3)) + "_down")
        }
        precondition(factors.isEmpty || gpu.emission == .plain(.bf16), "\(gpu.name): low-rank factors beside a GPU in \(String(describing: gpu.emission))")
        // What the ANE reads is f16 or codes: per-row tensors the steps' values (their element the engine's), weights
        // whose recipe their use tells.
        let told = Dictionary(uniqueKeysWithValues: ane.perRow.map { ($0.name, $0) })
        guard ane.touched.allSatisfy({ told[$0]?.type == .float16 }) else { return nil }
        let read = ane.residents.filter { neural($0) } + ane.groups.flatMap { g in g.weights.filter { e in g.forms.contains { neural(e, form: $0) } } }
        for (file, entries) in try Stage.byFile(read, files) {
            if try Weights.layout(entries, in: file).contains(where: { $0.type == .bfloat16 || $0.type == .float32 }) { return nil }
        }
        var d = gpu, renamed: [String: String] = [:], copies: [String: Set<String>] = [:]
        for i in d.perRow.indices where ane.touched.contains(d.perRow[i].name) {
            guard let a = told[d.perRow[i].name], d.perRow[i].type != .float16 else { continue }
            d.perRow[i].mixed = true
            d.perRow[i].neuralFactor = a.factor
            if let f = a.factor, !d.perRow.contains(where: { $0.name == f }), let r = told[f] { d.perRow.append(r) }
        }
        func merged(_ mine: [Weights.Entry], _ theirs: [Weights.Entry], forms: [String] = [""]) -> [Weights.Entry]? {
            var all = mine
            for e in theirs {
                let reading = forms.filter { neural(e, form: $0) }
                guard !reading.isEmpty else { continue }
                guard let m = mine.first(where: { $0.name == e.name }) else { all.append(e); continue }
                if m.key == e.key && m.recipe == e.recipe { continue }
                // A float product: the ANE's copy of the GPU's `[in, out]`, rounded to f16, for each form whose ANE reads it.
                if !reading.contains(""), m.key == e.key, e.recipe == .halfTransposed, m.recipe == .bfloatTransposed {
                    for f in reading { copies[f, default: []].insert(e.name) }
                    continue
                }
                if case .halfTransposed = e.recipe { return nil }
                renamed[e.name] = "ane.\(e.name)"
                all.append(("ane.\(e.name)", e.key, e.recipe))
            }
            return all
        }
        guard let residents = merged(d.residents, ane.residents) else { return nil }
        d.residents = residents
        for i in d.groups.indices {
            guard let w = merged(d.groups[i].weights, ane.groups[i].weights, forms: d.groups[i].forms) else { return nil }
            d.groups[i].weights = w
        }
        (d.beside, d.neuralCopies, d.neuralNames, d.neuralFactors) = (true, copies, renamed, factors)
        return d
    }

    /// **A weight's recipe by its use** (`Recipe.used`) in a GPU's format of `element` (`guarded`: f16 under the guard): a
    /// product's on the file's codes or its float weight `[in, out]` — in bf16 with its bias as its last row where it has
    /// one (`bias`: the bias's key; `Recipe.bfloatBiased`) —, a gain's or a bias's as it lies (in f32 where the file holds
    /// it so).
    static func recipe(_ e: Weights.Entry, _ use: Aicode.Flow.Use, guarded: Bool, element: NDArray.ScalarType,
                       files: [SafeTensors], bias: String? = nil) throws -> Weights.Entry {
        guard e.recipe == .used else { return e }
        guard let t = files.lazy.compactMap({ $0.tensors[e.key] }).first else { throw Failure("no file holds \(e.key)") }
        switch use {
        case .biased where t.dtype != "I8" && !guarded && element == .bfloat16:
            guard let bias else { throw Failure("\(e.name): a biased product whose bias no declaration holds") }
            return (e.name, e.key, .bfloatBiased(bias))
        case .product, .biased:
            if t.dtype == "I8" {
                guard e.key.hasSuffix(".weight") else { throw Failure("\(e.key): codes not named <module>.weight") }
                return (e.name, String(e.key.dropLast(".weight".count)), .codes)
            }
            return (e.name, e.key, guarded ? .halfTransposed : element == .float32 ? .floatTransposed : .bfloatTransposed)
        case .wide:
            // A product the model computes in f32 (an edge's, on weights the file keeps in f32 or f16): its weight as the
            // file keeps it, not the bits of a bf16 copy — exact in f32 as the function widens it, never wider than the file.
            if t.dtype == "I8" { return try recipe(e, .product, guarded: guarded, element: element, files: files) }
            if guarded { return (e.name, e.key, .halfTransposed) }
            // An f16 tensor is listed as f32 read from f16 (`SafeTensors.Tensor.stored`).
            if t.stored == .f16 { return (e.name, e.key, .halfTransposed) }
            if case .blocks = t.stored, element != .float32 { return (e.name, e.key, .bfloatTransposed) }
            return (e.name, e.key, t.dtype == "F32" || element == .float32 ? .floatTransposed : .bfloatTransposed)
        case .weight:
            // A gain or a bias the file holds in f32, read in f32 in the file's format: the reference keeps it so
            // (`_keep_in_fp32_modules`) and computes with it in f32 (a norm's `1 + w` in f32 before one rounding);
            // a step that computes in its element casts it there. Not the bits of a bf16 copy rounded at loading: a bias
            // so added enters the sum unrounded (an embedding's product and its f32 bias, 3.63e-3 of the fp64 reference
            // as a bf16 copy, 2.55e-3 so, on the M5 Pro).
            return (e.name, e.key, guarded ? .half : element == .float32 || t.dtype == "F32" ? .float : .bfloat16)
        case .joined:
            throw Failure("\(e.name): a bias laid in its product has no place of its own")
        case .read, .written:
            throw Failure("\(e.name): a weight read as rows or a tensor")
        }
    }

    /// A weight's argument as its slot lays it.
    private static func argument(_ slot: Weights.Slot) -> Aicode.Flow.Argument {
        .weight(shape: slot.shape, element: Aicode.Flow.scalarElement(slot.type))
    }

    /// **What the Flow steps tell of `d`** in `emission`, read from their trace at 64 rows, each form on its first group
    /// over every pass that serves it (a group's own tensors, `<group>.<name>`, told as the first group's):
    ///
    ///     a weight `used`    its recipe by its use (`Recipe.used`): a product's on the file's codes, or its float weight
    ///                        in the GPU's format; a gain's or a bias's as it is placed in it
    ///     a target           under the guard, one an argument `<names>_target` of the products of one input
    ///                        (`Aicode.Flow.target`), computed as the group's weights are read (`Recipe.target`)
    ///     a tensor `values`  the element of the GPU's format; under the guard, a factor where a step writes it a value
    ///                        kept under its factors and no step reads it whole — what the attention reads across rows
    ///                        (v), where one factor a row cannot go, is written as its true value
    ///
    /// The steps are traced in their order, so that a tensor's factor is told by its first write before a later step reads
    /// it; one read before any write (the stream an edge writes) is read with its factor, and the trace run again on what
    /// was told must tell the same. Values a step writes under one factor (q̂ and k̂, products of one input) take a column
    /// each, the same factor in both: 2 bytes a row, against a declaration that would name what the steps already say.
    static func told(_ d: Declaration, emission: Aicode.Flow.Emission, files: [SafeTensors]) throws -> Declaration {
        let guarded = emission.isGuarded
        let element: NDArray.ScalarType = switch emission {
        case .guarded: .float16
        case .plain(let e): Block.scalar(e)
        }
        precondition(element != .float16 || guarded, "\(d.name): a plain emission in f16")
        var d = d
        for i in d.perRow.indices where d.perRow[i].values { d.perRow[i].type = element }
        for i in d.tensors.indices { if let count = d.tensors[i].values { d.tensors[i].bytes = count * Layout.element(element) } }

        // Every weight by its name, the residents' and each group's: a form's groups are laid alike.
        let forms = Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) })
        var names: [String: Set<String>] = ["": Set(d.residents.map(\.name))], heldNames: [String: Set<String>] = [:]
        for g in d.groups {
            names[g.name] = Set(g.weights.map(\.name))
            if !g.held.isEmpty { heldNames[g.name] = Set(g.held.map(\.name)) }
        }
        let resolver = Resolver(d, forms: forms, weights: names, held: heldNames)
        let tensors = Dictionary(uniqueKeysWithValues: d.tensors.map { ($0.name, $0.bytes) }), rows = d.rows
        let factorOf = Dictionary(uniqueKeysWithValues: d.perRow.filter(\.values).flatMap { r in
            [("\(r.name)_factor", r)] + (r.next.map { [("\($0)_factor", r)] } ?? [])
        })

        /// What the trace tells, the steps' contexts writing it as they ask.
        final class Told: @unchecked Sendable {
            /// Each weight's use by its form and its name ("" the residents'): two forms' weights of one name are two weights.
            var uses: [String: [String: Aicode.Flow.Use]] = [:]
            var factors: [String: Bool] = [:]
            var targets: [String: [[String]]] = [:]
            var touched = Set<String>(), neuralWeights: [String: Set<String>] = [:]
            var failures: [String] = []
            /// The step's names read as weights, those read or written as values (rows or a tensor), those refused.
            var weightNames = Set<String>(), valueNames = Set<String>(), refused = Set<String>()
        }
        let told = Told()

        // Each form traced on its first group, over every pass that serves it: a pass may bind a step's names to tensors
        // of its own (a cache it alone writes). What a step reads whole, by its per-row tensor: no factor goes there.
        var whole = Set<String>()
        let used = d.used
        // The forms the ANE calls: what another's steps touch and read — a form no shared pass serves — is the GPU's alone,
        // tells nothing of the ANE's side (`beside`) and refuses it nothing.
        let called = Set(d.neuralForms.map(\.name))
        var firsts: [(form: Form, group: Group, pass: Pass?)] = []
        for form in used {
            guard let group = d.groups.first(where: { $0.forms.contains(form.name) })?.narrowed(to: form.name) else { continue }
            let passes = d.passes.filter { $0.serves(form) }
            for pass in passes.isEmpty ? [nil] : passes.map(Optional.some) {
                firsts.append((form, group, pass))
                for step in form.steps {
                    let bound = Set(step.bind.keys).union(pass?.bind.keys ?? [:].keys).union(form.bind.keys)
                    for name in step.whole.union(bound) {
                        if case .rows(let t, _, true)? = resolver.resolved(name, input: true, group: group, pass: pass, step: step, call: [:]) { whole.insert(t) }
                    }
                }
            }
        }

        let wholes = whole, residents = d.residents
        /// The context a step (`step`, of `group` over `pass`) or an edge (`edge`: its writes tell no factor) is traced in,
        /// `label` naming it in a failure.
        func context(_ label: String, either: Bool, edge: Bool, group: Group?, pass: Pass?, step: Step?, bind: [String: Bind],
                     frozen: Bool, beyond: Form? = nil) -> Aicode.Flow.Context {
            let reach = pass != nil ? group.flatMap { forms[$0.form] }.map(d.reach) ?? rows : rows
            return Aicode.Flow.Context { asked, asking in
                // Past the frontier, the second range's in place of the first's (`Form.beyond`), a product's bias too.
                let name = beyond?.beyond(asked) ?? asked
                let use: Aicode.Flow.Use = if case .biased(let b) = asking { .biased(beyond?.beyond(b) ?? b) } else { asking }
                // One name, one thing in a step: an input of a weight's name resolves to the weight (`Resolver`),
                // and a fused function meets a step's names in one space (`Aicode.Flow.Name`), where a value of a
                // weight's name takes the weight's place and fails far from its cause. Refused here by its step
                // and its name, the value resolved as such so that the trace runs on to the step's end.
                var target = resolver.resolved(name, input: use.input, group: group, pass: pass, step: step, call: bind)
                if case .weight? = target, use == .read,
                   let value = resolver.resolved(name, input: false, group: group, pass: pass, step: step, call: bind) {
                    if told.refused.insert(name).inserted { told.failures.append("\(name): read as a value, the name of a weight") }
                    target = value
                }
                switch target {
                case .weight?: told.weightNames.insert(name)
                case .rows?, .tensor?: told.valueNames.insert(name)
                case nil: break
                }
                if told.weightNames.contains(name) && told.valueNames.contains(name) && told.refused.insert(name).inserted {
                    told.failures.append("\(name): a weight and a value of one name")
                }
                switch target {
                case .rows(let t, let next, let all)?:
                    guard let r = resolver.perRow[t] else { return nil }
                    if either { told.touched.insert(t) }
                    var factor = r.factor.map { f in next ? resolver.perRow[f]?.next ?? f : f }
                    if r.values && guarded {
                        if case .written(let kept) = use, !edge {
                            let wanted = kept && !wholes.contains(t)
                            if let had = told.factors[t] {
                                // Two writers, one under its factors, one a true value (two forms sharing a value's
                                // name): the tensor holds a factor, the true value brought under 2¹⁴ (`Flow.write`).
                                if had != wanted {
                                    if !frozen { told.factors[t] = true }
                                    else if wanted { told.failures.append("\(t): a factor told \(had), a write by \(label) wants \(wanted)") }
                                }
                            } else if frozen {
                                told.failures.append("\(t): written by \(label), no factor told")
                            } else {
                                told.factors[t] = wanted
                            }
                        }
                        let base = next ? r.next ?? t : t
                        factor = told.factors[t] ?? !wholes.contains(t) ? "\(base)_factor" : nil
                    }
                    return .rows(width: r.width, element: Aicode.Flow.scalarElement(r.type), count: r.rows ?? reach, whole: all, factor: factor)
                case .tensor(let t, _)?:
                    return tensors[t].map { .tensor(bytes: $0) }
                case .weight(let w)?:
                    // A weight the group holds (`Group.held`, `<group>.<name>`) told by its own name: a form's groups hold theirs alike.
                    let kept = group.flatMap { g in g.held.first { "\(g.name).\($0.name)" == w } }
                    func declared(_ w: String) -> Weights.Entry? {
                        group?.weights.first(where: { $0.name == w }) ?? residents.first(where: { $0.name == w })
                    }
                    guard let e = kept.map({ (w, $0.key, $0.recipe) }) ?? declared(w) else { return nil }
                    let named = kept?.name ?? w
                    let scope = group.flatMap { g in kept != nil || g.weights.contains { $0.name == w } ? g.form : nil } ?? ""
                    if either { told.neuralWeights[scope, default: []].insert(w) }
                    if let u = told.uses[scope]?[named], u != use { told.failures.append("\(named): a weight read by \(u) and by \(use)") }
                    told.uses[scope, default: [:]][named] = use
                    // A bias laid in its product's weight: no argument of its own.
                    if use == .joined { return nil }
                    do {
                        var bias: String?
                        if case .biased(let b) = use { bias = declared(b)?.key }
                        let r = try recipe(e, use, guarded: guarded, element: element, files: files, bias: bias)
                        guard let file = files.first(where: { Stage.holds(r, $0) }), let slot = try Weights.layout([r], in: file).first else { return nil }
                        return argument(slot)
                    } catch {
                        told.failures.append("\(w): \(error)")
                        return nil
                    }
                case nil:
                    // A factor of the steps' values, as the engine names it.
                    guard guarded, let r = factorOf[name] else { return nil }
                    return .rows(width: Aicode.Flow.factorColumns, element: .f16, count: r.rows ?? reach, whole: false, factor: nil)
                }
            }
        }
        /// The targets `module`'s products read, added to `owner`'s (a form's, or "" the residents').
        func targeted(_ module: Aicode.Module, _ owner: String, beyond: Form? = nil) {
            for n in module.argumentNames {
                if let t = Aicode.Flow.targeted(beyond?.beyond(n) ?? n), told.targets[owner]?.contains(t) != true { told.targets[owner, default: []].append(t) }
            }
        }
        let edges = d.flowEdges
        func trace(frozen: Bool) throws {
            for (form, group, pass) in firsts {
                for step in form.steps {
                    (told.weightNames, told.valueNames, told.refused) = ([], [], [])
                    let c = context(step.name, either: step.unit == .either && called.contains(form.name), edge: false, group: group, pass: pass, step: step, bind: [:], frozen: frozen)
                    let module = try Aicode.Flow.module(rows: 64, emission: emission, context: c) { try step.body($0) }
                    if !told.failures.isEmpty { throw Failure("\(d.name), \(form.name).\(step.name): " + told.failures.joined(separator: "; ")) }
                    targeted(module, form.name)
                    // Its weights past the frontier told by the same step: the GPU's alone, the ANE's rows before it.
                    guard form.frontier(pass) != nil else { continue }
                    (told.weightNames, told.valueNames, told.refused) = ([], [], [])
                    let past = context(step.name, either: false, edge: false, group: group, pass: pass, step: step, bind: [:], frozen: frozen, beyond: form)
                    let other = try Aicode.Flow.module(rows: 64, emission: emission, context: past) { try step.body($0) }
                    if !told.failures.isEmpty { throw Failure("\(d.name), \(form.name).\(step.name) past the frontier: " + told.failures.joined(separator: "; ")) }
                    targeted(other, form.name, beyond: form)
                }
            }
            // The edges after the steps: what they write takes the factor the steps tell.
            for edge in edges {
                (told.weightNames, told.valueNames, told.refused) = ([], [], [])
                let group = edge.form.flatMap { f in d.groups.first { $0.forms.contains(f) }?.narrowed(to: f) }
                if let f = edge.form, group == nil { throw Failure("\(d.name), edge \(edge.name): no group of form \(f)") }
                let c = context("edge \(edge.name)", either: false, edge: true, group: group, pass: nil, step: nil, bind: edge.bind, frozen: frozen)
                let module = try Aicode.Flow.module(rows: edge.rows, emission: emission, context: c) { try edge.body($0) }
                if !told.failures.isEmpty { throw Failure("\(d.name), edge \(edge.name): " + told.failures.joined(separator: "; ")) }
                targeted(module, edge.form ?? "")
            }
        }
        try trace(frozen: false)
        try trace(frozen: true)
        // A group's own per-row tensor (`<group>.<name>`, a layer's cache) told as its form's first group's, which the
        // trace read: a form's groups are laid alike.
        for (form, first, _) in firsts {
            for g in d.groups where g.forms.contains(form.name) && g.name != first.name {
                for r in d.perRow where r.values && r.name.hasPrefix(g.name + ".") {
                    let twin = first.name + r.name.dropFirst(g.name.count)
                    if told.factors[r.name] == nil, let f = told.factors[twin] { told.factors[r.name] = f }
                    if told.touched.contains(twin) { told.touched.insert(r.name) }
                }
            }
        }
        (d.touched, d.neuralWeights) = (told.touched, told.neuralWeights)

        // The per-row tensors told: each factor beside its tensor, a stream's beside its other buffer.
        for i in d.perRow.indices where d.perRow[i].values {
            let r = d.perRow[i]
            d.perRow[i].values = false
            guard guarded else { continue }
            // Written by no step (an edge's, the CPU's): held as the guard holds rows, with a factor, unless a step reads it whole.
            guard told.factors[r.name] ?? !wholes.contains(r.name) else { continue }
            d.perRow[i].factor = "\(r.name)_factor"
            d.perRow.append(Rows("\(r.name)_factor", width: Aicode.Flow.factorColumns, .float16, next: r.next.map { "\($0)_factor" }, rows: r.rows, apart: r.apart))
        }

        // The weights told: each used by its use, the targets after the group's weights; a bias laid in its product's
        // weight has no place of its own.
        // A group of several forms lays a weight once: every form that reads it reads it alike.
        func resolved(_ es: [Weights.Entry], _ owner: String, forms: [String]) throws -> [Weights.Entry] {
            try es.compactMap { e in
                guard e.recipe == .used else { return e }
                let uses = forms.compactMap { told.uses[$0]?[e.name] }
                guard let use = uses.first else { throw Failure("\(d.name): \(owner)\(e.name), a weight no Flow step reads") }
                guard uses.allSatisfy({ $0 == use }) else { throw Failure("\(d.name): \(owner)\(e.name), read apart by the forms \(forms)") }
                if use == .joined { return nil }
                var bias: String?
                if case .biased(let b) = use {
                    guard let key = (es + d.residents).first(where: { $0.name == b })?.key else { throw Failure("\(d.name): \(owner)\(e.name), its bias \(b) undeclared") }
                    bias = key
                }
                return try recipe(e, use, guarded: guarded, element: element, files: files, bias: bias)
            }
        }
        d.residents = try resolved(d.residents, "", forms: [""]) + (told.targets[""] ?? []).map { (Aicode.Flow.target($0), "", .target($0)) }
        for i in d.groups.indices {
            let g = d.groups[i]
            if (g.weights + g.held).contains(where: { if case .target = $0.recipe { true } else { false } }) {
                throw Failure("\(d.name): \(g.name) declares a target its Flow steps tell")
            }
            // A target where the group holds its products, among its weights or those it holds (what an edge reads before
            // the cycles): an edge within the form may read one a group of it lacks (a block without modulation).
            func targets(_ es: [Weights.Entry]) -> [Weights.Entry] {
                let names = Set(es.map(\.name))
                var all: [[String]] = []
                for f in g.forms { for t in told.targets[f] ?? [] where t.allSatisfy(names.contains) && !all.contains(t) { all.append(t) } }
                return all.map { (Aicode.Flow.target($0), "", .target($0)) }
            }
            d.groups[i].weights = try resolved(g.weights, g.name + ".", forms: g.forms) + targets(g.weights)
            d.groups[i].held = try resolved(g.held, g.name + ".", forms: g.forms) + targets(g.held)
        }
        return d
    }
}
