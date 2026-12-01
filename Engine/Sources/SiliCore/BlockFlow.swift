import CoreAI
import Foundation

/// **The forms written in Flow** (`Form.init(_:steps:bind:)`): their steps' modules made by the engine at the block's
/// opening, each body emitted by `Aicode.Flow` over the arguments as the block binds them.
extension Block {
    /// **`d`, its Flow forms' modules made**: each step's function the module of its body (`Aicode.Flow.module`) at the
    /// build's rows, in `d.emission` for the GPU and under the guard on its copy of the codes for the ANE, its arguments
    /// told by the views' own resolution (`Resolver`), so that what a body reads is what the block binds:
    ///
    ///     a per-row tensor   its width, element and rows (all of them where the step reads it whole), its factor's name
    ///                        (its other buffer's, for a stream's other buffer)
    ///     a weight           as its recipe lays it (`Weights.layout`); transposed, a float product as the file lays it
    ///     a tensor           its bytes (a row of it: the whole tensor's)
    ///
    /// A form's arguments are told by its first group and the first pass that serves it: its groups' weights are laid
    /// alike, and a pass binds nothing a Flow form reads differently.
    static func flowing(_ d: Declaration, files: [SafeTensors]) throws -> Declaration {
        guard d.forms.contains(where: \.flows) else { return d }
        guard let emission = d.emission else { throw Failure("\(d.name): forms of Flow steps and no emission declared") }
        var weights: [String: [String: Aicode.Flow.Argument]] = [:], names: [String: Set<String>] = [:], held: [String: Set<String>] = [:]
        func laid(_ entries: [Weights.Entry], prefix: String = "") throws -> [String: Aicode.Flow.Argument] {
            var all: [String: Aicode.Flow.Argument] = [:]
            for (file, es) in try Stage.byFile(entries, files) {
                for e in es {
                    for slot in try Weights.layout([e], in: file) {
                        let file: Bool = switch e.recipe { case .product, .codes: true; default: false }
                        all[prefix + slot.name] = .weight(shape: slot.shape, element: Aicode.Flow.scalarElement(slot.type),
                                                          transposed: file && slot.type != .int8 && slot.shape.count == 2)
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

        var flowing = d
        for (i, form) in d.forms.enumerated() where form.flows {
            guard let group = d.groups.first(where: { $0.form == form.name }) else { continue }
            let pass = d.passes.first { $0.serves(form) }
            var contexts: [String: Aicode.Flow.Context] = [:]
            for step in form.steps {
                contexts[step.name] = Aicode.Flow.Context { name, input in
                    switch resolver.resolved(name, input: input, group: group, pass: pass, step: step, call: [:]) {
                    case .rows(let t, let next, let whole)?:
                        guard let r = resolver.perRow[t] else { return nil }
                        let factor = r.factor.map { f in next ? resolver.perRow[f]?.next ?? f : f }
                        return .rows(width: r.width, element: Aicode.Flow.scalarElement(r.type), count: r.rows ?? rows, whole: whole, factor: factor)
                    case .tensor(let t, _)?: return tensors[t].map { .tensor(bytes: $0) }
                    case .weight(let w)?: return laidOut[group.name]?[w] ?? laidOut[""]?[w]
                    case nil: return nil
                    }
                }
            }
            let steps = Dictionary(uniqueKeysWithValues: form.steps.map { ($0.name, $0) })
            flowing.forms[i].contexts = contexts
            flowing.forms[i].module = { [contexts] name, build in
                guard let step = steps[name], let body = step.body else { preconditionFailure("\(form.name): no Flow step \(name)") }
                return try Aicode.Flow.module(rows: build.rows, emission: build.neural ? .guarded(neural: true) : emission,
                                              tapped: build.tapped, context: contexts[name]!) { try body($0) }
            }
        }
        return flowing
    }
}
