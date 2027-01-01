import CoreAI
import Foundation

/// **An argument bound by its name** (`Resolver`): a weight, a tensor or rows; a call's views over the arena.
extension Block {
    /// What an argument resolves to: a weight by its name; a tensor (a row of it); a per-row tensor, its stream's other
    /// buffer, from row 0.
    enum Target: Equatable { case weight(String), tensor(String, row: Int?), rows(String, next: Bool, whole: Bool) }

    struct Resolver: Sendable {
        let forms: [String: Form]
        let perRow: [String: Rows]
        let nextOf: [String: String]
        /// Each per-row tensor's factor, by the factor's name: its tensor's.
        let factorOf: [String: String]
        /// **A per-row tensor's factor**: the guard's on a GPU in f16 (`factor`), or the ANE's rows' beside a GPU in another
        /// format (`neuralFactor`): a binding that moves the rows moves either.
        static func factor(_ r: Rows) -> String? { r.factor ?? r.neuralFactor }
        let tensorNames: Set<String>
        /// Each group's weights' names, the residents' under ""; each group's held weights' (`Group.held`).
        let weightNames: [String: Set<String>]
        let heldNames: [String: Set<String>]

        init(_ d: Declaration, forms: [String: Form], weights: [String: Set<String>], held: [String: Set<String>] = [:]) {
            self.forms = forms
            perRow = Dictionary(uniqueKeysWithValues: d.perRow.map { ($0.name, $0) })
            nextOf = Dictionary(uniqueKeysWithValues: d.perRow.compactMap { r in r.next.map { ($0, r.name) } })
            factorOf = Dictionary(uniqueKeysWithValues: d.perRow.compactMap { r in Self.factor(r).map { ($0, r.name) } })
            tensorNames = Set(d.tensors.map(\.name))
            weightNames = weights
            heldNames = held
        }

        /// `shadowed`: an input of the name of one of the function's outputs (a product's codes, and its result): the
        /// bindings are the output's. A per-row tensor named — by the argument, a binding or `whole` — is the group's own
        /// (`<group>.<name>`) where the group has one: a layer's cache, a layer's keys.
        func resolve(_ arg: String, input: Bool, shadowed: Bool = false, group: Group?, pass: Pass?, step: Step?, call: [String: Bind]) -> Target {
            guard let target = resolved(arg, input: input, shadowed: shadowed, group: group, pass: pass, step: step, call: call) else {
                preconditionFailure("no binding for \(arg)\(group.map { " in \($0.name)" } ?? "")\(step.map { ", step \($0.name)" } ?? "")")
            }
            return target
        }

        /// `resolve`'s target, or nil for a name nothing binds (an argument a Flow step asks after: a product's low-rank path).
        func resolved(_ arg: String, input: Bool, shadowed: Bool = false, group: Group?, pass: Pass?, step: Step?, call: [String: Bind]) -> Target? {
            let target = named(arg, input: input, shadowed: shadowed, group: group, pass: pass, step: step, call: call)
            if case .rows(let t, let next, let whole)? = target, let g = group, perRow["\(g.name).\(t)"] != nil {
                return .rows("\(g.name).\(t)", next: next, whole: whole)
            }
            // A tensor the group has its own of (`<group>.<name>`): what a group's edge computes once and its runs read.
            if case .tensor(let t, let row)? = target, let g = group, tensorNames.contains("\(g.name).\(t)") { return .tensor("\(g.name).\(t)", row: row) }
            return target
        }

        private func named(_ arg: String, input: Bool, shadowed: Bool, group: Group?, pass: Pass?, step: Step?, call: [String: Bind]) -> Target? {
            let form = group.map { forms[$0.form]! }
            if !shadowed, let b = call[arg] ?? step?.bind[arg] ?? pass?.bind[arg] ?? form?.bind[arg] {
                switch b {
                // A name the step reads whole, bound elsewhere, read whole there (a form drawn from a graph binds its names
                // to the declaration's once for all its steps).
                case .rows(let t): return .rows(t, next: false, whole: input && step?.whole.contains(arg) == true)
                case .next(let t): return .rows(t, next: true, whole: false)
                case .whole(let t): return .rows(t, next: false, whole: true)
                case .tensor(let t): return .tensor(t, row: nil)
                case .row(let t, let i): return .tensor(t, row: i)
                }
            }
            // A factor follows its rows where a binding moves them: a form's functions are made on the first pass serving
            // it, which names a per-row tensor's factor as its own (`mask_factor`); a pass binding the rows elsewhere
            // (`mask` to `mask-target`) binds their factor with them.
            if !shadowed, let t = factorOf[arg], call[t] ?? step?.bind[t] ?? pass?.bind[t] ?? form?.bind[t] != nil,
               case .rows(let u, let next, let whole)? = named(t, input: input, shadowed: false, group: group, pass: pass, step: step, call: call),
               let f = perRow[u].flatMap(Self.factor) {
                return .rows(f, next: next, whole: whole)
            }
            // The factor of a stream's other buffer (`y_factor`) follows that buffer where a binding moves it (`y` to
            // `x2`'s other buffer, a pass over a stream of its own): else the pass's writes would leave their factors in
            // the first stream's.
            if !shadowed, let s = nextOf[arg], let t = factorOf[s], let n = perRow[t]?.next,
               call[n] ?? step?.bind[n] ?? pass?.bind[n] ?? form?.bind[n] != nil,
               case .rows(let u, let next, let whole)? = named(n, input: input, shadowed: false, group: group, pass: pass, step: step, call: call),
               let f = perRow[u].flatMap(Self.factor) {
                return .rows(f, next: next, whole: whole)
            }
            if step?.whole.contains(arg) == true { return .rows(arg, next: false, whole: true) }
            if input, let g = group, weightNames[g.name]?.contains(arg) == true { return .weight(arg) }
            if input, let g = group, heldNames[g.name]?.contains(arg) == true { return .weight("\(g.name).\(arg)") }
            if input, weightNames[""]?.contains(arg) == true { return .weight(arg) }
            if perRow[arg] != nil || group.map({ perRow["\($0.name).\(arg)"] != nil }) == true { return .rows(arg, next: false, whole: false) }
            if let s = nextOf[arg] { return .rows(s, next: true, whole: false) }
            if let g = group, tensorNames.contains("\(g.name).\(arg)") { return .tensor("\(g.name).\(arg)", row: nil) }
            if tensorNames.contains(arg) { return .tensor(arg, row: nil) }
            return nil
        }
    }

    /// The stage's tensor of per-row tensor `name`: a stream's current buffer or its other.
    func tensor(_ name: String, next: Bool) -> String {
        guard let c = current[name] else { return name }
        return "\(name)#\(next ? 1 - c : c)"
    }

    /// The views of function `f`'s arguments and results over rows from `start` (the ANE's: surfaces);
    /// a fused function's (`fused`, of its form's steps), each bound as its step binds it (`Fusion.Bound`); `beyond`, a call
    /// past the pass's frontier, as its form binds it there (`Form.beyond`).
    func views(_ f: String, start: Int, group: Group?, pass: Pass?, step: Step?, fused: (Fusion.Fused, Form)? = nil, call: [String: Bind],
               neural: Bool, beside: Build.Beside? = nil, beyond: Form? = nil, written: inout Set<String>) -> (inputs: [String: View], outputs: [(String, View)]) {
        let sig = signatures[f]!, outputs = Set(sig.outputs.map(\.0))
        let all = Set((sig.inputs + sig.outputs).map(\.0))
        func target(_ arg: String, input: Bool) -> Target {
            // The ANE's rows of a mixed tensor in a GPU's function beside it (`Aicode.Flow.Beside`): `<arg>`'s, or their factor.
            if let (base, factor) = Aicode.Flow.Beside.base(arg) {
                guard case .rows(let t, let next, let whole) = target(base, input: input) else { preconditionFailure("\(f).\(arg): not rows") }
                guard factor else { return .rows(t, next: next, whole: whole) }
                guard let n = perRow[t]?.neuralFactor else { preconditionFailure("\(f).\(arg): \(t) has no factor on the ANE's rows") }
                return .rows(n, next: next, whole: whole)
            }
            guard let (fused, form) = fused else {
                return resolver.resolve(beyond?.beyond(arg) ?? arg, input: input, shadowed: input && outputs.contains(arg), group: group, pass: pass, step: step, call: call)
            }
            guard let b = (input ? fused.inputs : fused.outputs)[arg] else { preconditionFailure("\(f).\(arg): bound by no step") }
            return resolver.resolve(beyond?.beyond(b.local) ?? b.local, input: input, shadowed: b.shadowed, group: group, pass: pass, step: form.steps[b.step], call: call)
        }
        func view(_ arg: String, _ shape: [Int], _ type: NDArray.ScalarType, input: Bool) -> View {
            switch target(arg, input: input) {
            case .weight(let w):
                // Codes the ANE reads from its copy, and a float product beside a GPU in another format; a weight of the same
                // name in f16 (another form's) as it lies.
                if neural && (type == .int8 || declaration.copied(group?.form ?? "", w)), case let c = Self.copied(w, half: type != .int8), copies.contains(c) {
                    return stage.neuralView(Self.copy(c), shape, type)
                }
                // A weight the ANE reads under a name of its own (a gain in f16 beside the GPU's bf16).
                let w = neural ? declaration.neuralNames[w] ?? w : w
                guard let p = held?.weights.weights[w] ?? stage.residents[w] else { preconditionFailure("\(f): no weight \(w)") }
                return stage.view(p, shape)
            case .tensor(let t, _) where neural && declaration.neuralFactors.contains(t):
                // A low-rank factor beside a GPU in another format, from the ANE's copy in f16.
                return stage.neuralView(Self.copy(Self.factorCopied(t, group: group?.name ?? "")), shape, type)
            case .tensor(let t, let row):
                let offset = row.map { $0 * Arena.aligned(shape.reduce(1, *) * Layout.element(type)) } ?? 0
                return neural ? stage.neuralView(t, shape, type, bytes: offset) : stage.view(t, shape, type, bytes: offset)
            case .rows(let t, let next, let whole):
                guard let r = perRow[t] else { preconditionFailure("\(f).\(arg): no per-row tensor \(t)") }
                // A mixed tensor's ANE's rows, in f16 on its two bytes a value (the ANE's, or a GPU's beside it); its other rows
                // past them where both are read.
                let ane = Aicode.Flow.Beside.base(arg) != nil
                precondition(r.type == type || ((ane || neural) && r.mixed && type == .float16), "\(f).\(arg): \(t) is \(r.type), the function reads \(type)")
                if !input && current[t] != nil && next { written.insert(t) }
                let past = !ane && all.contains(Aicode.Flow.Beside.neural(arg)) ? beside.map { whole ? $0.whole : $0.rows } ?? 0 : 0
                let name = tensor(t, next: next), offset = (whole ? past : start + past) * r.rowBytes
                precondition(offset + shape.reduce(1, *) * Layout.element(type) <= (r.rows ?? declaration.rows) * r.rowBytes,
                             "\(f).\(arg): past the rows of \(t)")
                return neural ? stage.neuralView(name, shape, type, bytes: offset) : stage.view(name, shape, type, bytes: offset)
            }
        }
        var inputs: [String: View] = [:]
        for (n, s, t) in sig.inputs { inputs[n] = view(n, s, t, input: true) }
        return (inputs, sig.outputs.map { n, s, t in (n, view(n, s, t, input: false)) })
    }
}
