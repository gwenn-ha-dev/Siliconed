import CoreAI
import Foundation

/// **Every function a block builds, listed** (`functions`), nothing written, compiled nor allocated: what a judge
/// compares of two declarations of one block — each function's module, and what each of its names is in each of its
/// calls, so that two functions alike over names bound alike are the same block's.
extension Block {
    /// **A function of the block**: its name (`gpu`, `neural`, `edge`), its unit, its module, and its calls.
    public struct Listed {
        public let name: String
        public let neural: Bool
        public let module: Aicode.Module
        public let calls: [Call]
    }

    /// **One call of a function**: its group (nil: none, the residents'), its pass (nil: an edge's or a conversion's),
    /// and what each argument and output is there, by its name in the module:
    ///
    ///     rows x | rows x next | rows k whole    a per-row tensor's call's rows, its stream's other buffer, every row
    ///     tensor mask-first | tensor t row 2     a tensor, a row of it
    ///     weight <key> [shape] type              a weight by its file's key (a product's scales: `<key>_scale`), as laid
    ///     … ane copy                             the ANE's own copy of it
    ///     unbound                                nothing in that call (an edge a group of its form never calls)
    public struct Call: Hashable {
        public let group: String?, pass: String?
        /// Past its pass's frontier (`Pass.frontier`).
        public var beyond = false
        public let bound: [String: String]
    }

    /// **The functions of `declared` over `files` at `share`** (the GPU alone, or a control's rows; in flight, the share
    /// this Mac starts at), at every height the block plans at (`heights`): the GPU's of every form over every pass, the
    /// ANE's at its unit, the edges', the streams' conversions — what `prepare` specializes, from the same code.
    public static func functions(_ declared: Declaration, files: [SafeTensors], share: Share) throws -> [Listed] {
        let d = try flowing(declared, files: files)
        let used = d.used, key = d.shareable > 0 ? try Self.key(d.neuralForms, shareable: d.shareable) : ""
        let (unit, units) = try Self.share(d, share, key: key, measured: ThisMac())
        let made = try Self.made(d, files: files, unit: unit, units: units)
        let weights = try Self.laidWeights(d, files: files)
        let r = made.resolver
        func said(_ t: Target?, group: Group?, neural: Bool, int8: Bool) -> String {
            switch t {
            case nil: return "unbound"
            case .weight(let w)?:
                let copied = neural && (int8 || d.copied(group?.form ?? "", w)), name = neural && !copied ? d.neuralNames[w] ?? w : w
                let laid = group.flatMap { weights[$0.name]?[name] } ?? weights[""]?[name] ?? "weight \(name)?"
                return laid + (copied ? " ane copy" : "")
            case .tensor(let t, let row)?: return "tensor \(t)" + (row.map { " row \($0)" } ?? "")
            case .rows(let t, let next, let whole)?: return "rows \(t)" + (next ? " next" : "") + (whole ? " whole" : "")
            }
        }
        var all: [Listed] = []
        // A function of a form's steps: each name as its step binds it, in each call of the form over its passes.
        func listed(_ name: String, _ m: Aicode.Module, form f: Form, passes: Set<String>?, neural: Bool,
                    step: (String, Bool) -> (step: Step, local: String, shadowed: Bool)) -> Listed {
            let sig = Signature(m)
            let calls = Self.calls(d, f).filter { passes?.contains($0.pass.name) ?? ($0.pass.shareable != nil && !$0.beyond) }.map { g, p, beyond in
                var bound: [String: String] = [:]
                for (names, input) in [(sig.inputs, true), (sig.outputs, false)] {
                    for (n, _, type) in names {
                        // The ANE's rows of a mixed tensor in a GPU's function beside it: its rows', or their factor.
                        let (base, factor) = Aicode.Flow.Beside.base(n) ?? (n, false)
                        let (s, local, shadowed) = step(base, input)
                        var t = r.resolved(beyond ? f.beyond(local) : local, input: input, shadowed: shadowed, group: g, pass: p, step: s, call: [:])
                        if Aicode.Flow.Beside.base(n) != nil, case .rows(let u, let next, let whole)? = t {
                            t = .rows(factor ? r.perRow[u]?.neuralFactor ?? "\(u)?" : u, next: next, whole: whole)
                            bound[n] = said(t, group: g, neural: false, int8: false) + " ane"
                            continue
                        }
                        bound[n] = said(t, group: g, neural: neural, int8: type == .int8)
                    }
                }
                return Call(group: g.name, pass: p.name, beyond: beyond, bound: bound)
            }
            return Listed(name: name, neural: neural, module: m, calls: calls)
        }
        // The ANE's, a step each, over the passes it shares.
        for f in d.neuralForms where units > 0 {
            for s in f.steps where s.unit == .either {
                let name = neural(f.name, s.name, unit), outputs = Set(Signature(made.modules[name]!.module).outputs.map(\.0))
                all.append(listed(name, made.modules[name]!.module, form: f, passes: nil, neural: true) { n, input in (s, n, input && outputs.contains(n)) })
            }
        }
        // The GPU's, at every height: fused, each name as its step binds it (`Fusion.Bound`); alone, its step's.
        var seen = Set<String>()
        for cut in heights(d) {
            for (name, spec) in steps(d, used, fusions: made.fusions, neural: units * unit, unit: unit, cut: cut) where seen.insert(name).inserted {
                let m = try module(spec), outputs = Set(Signature(m).outputs.map(\.0))
                all.append(listed(name, m, form: spec.form, passes: spec.passes, neural: false) { n, input in
                    guard let fused = spec.fused else { return (spec.form.steps[spec.steps.lowerBound], n, input && outputs.contains(n)) }
                    guard let b = (input ? fused.inputs : fused.outputs)[n] else { preconditionFailure("\(name).\(n): bound by no step") }
                    return (spec.form.steps[b.step], b.local, b.shadowed)
                })
            }
        }
        // The edges: within each group of their form (`run`'s `before`), or none; the conversions, the streams'.
        for (name, m) in made.modules where name.hasPrefix("edge-") {
            let sig = Signature(m.module), edge = d.flowEdges.first { Self.edge($0.name) == name }
            let groups: [Group?] = edge?.form.map { f in d.groups.filter { $0.forms.contains(f) }.map { $0.narrowed(to: f) } } ?? [nil]
            let calls = groups.map { g in
                var bound: [String: String] = [:]
                let outputs = Set(sig.outputs.map(\.0))
                for (names, input) in [(sig.inputs, true), (sig.outputs, false)] {
                    for (n, _, type) in names {
                        let (base, _) = Aicode.Flow.Beside.base(n) ?? (n, false)
                        let t = r.resolved(base, input: input, shadowed: input && outputs.contains(n), group: g, pass: nil, step: nil, call: edge?.bind ?? [:])
                        bound[n] = said(t, group: g, neural: m.unit == .neuralEngine, int8: type == .int8) + (base != n ? " ane" : "")
                    }
                }
                return Call(group: g?.name, pass: nil, bound: bound)
            }
            all.append(Listed(name: name, neural: m.unit == .neuralEngine, module: m.module, calls: calls))
        }
        return all
    }

    /// **Each weight as said by the name a function reads it under**, group by group ("" the residents'; a held weight
    /// `<group>.<name>` in its group's): its file's key and the slot's suffix past the entry's name (a product's
    /// `_scale`), its shape and its type as laid.
    static func laidWeights(_ d: Declaration, files: [SafeTensors]) throws -> [String: [String: String]] {
        func laid(_ entries: [Weights.Entry], prefix: String = "") throws -> [String: String] {
            var all: [String: String] = [:]
            for (file, es) in try Stage.byFile(entries, files) {
                for e in es {
                    for s in try Weights.layout([e], in: file) {
                        all[prefix + s.name] = "weight \(e.key)\(s.name.dropFirst(e.name.count)) \(s.shape) \(s.type)"
                    }
                }
            }
            return all
        }
        var all = ["": try laid(d.residents)]
        for g in d.groups { all[g.name] = try laid(g.weights).merging(try laid(g.held, prefix: g.name + ".")) { a, _ in a } }
        return all
    }
}
