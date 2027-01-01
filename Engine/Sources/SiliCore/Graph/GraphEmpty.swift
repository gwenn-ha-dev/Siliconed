import Foundation

/// **An operation of the GPU on a value of no element, refused by its name** before any function of Core AI is written:
/// a part of a size at 0 a product still reads. Written, it stopped the process, on a precondition of the shapes or on
/// an assertion of MPS (a buffer of 0 bytes). Judged on what a function computes, at the sizes it is written at: not on
/// what the program's identities (`NeutralGraph.program`) or an edge's plan leave out, nor on the CPU's operations.
extension NeutralGraph {
    /// Refuses operation `op` (`what` its program) where one of `values`, those it reads and gives, has no element.
    static func refuseEmpty(_ op: String, _ values: [(name: String, shape: [Int])], what: String) throws {
        guard let v = values.first(where: { $0.shape.contains(0) }) else { return }
        throw Failure("\(what): \(op): \(v.name) \(v.shape) has no element, no operation of the GPU computes on it")
    }

    /// The same of `nodes`, a function's operations: `types` the values they read from outside it.
    static func refuseEmpty(_ nodes: [Node], types: [String: Tensor], at sizes: [String: Int], what: String) throws {
        var types = types
        for n in nodes {
            let given = n.results.compactMap { r -> Tensor? in if case .tensor(let t)? = r { t } else { nil } }
            let read = try n.operands.compactMap { v in try types[v].map { (name: v, shape: try $0.shape(sizes)) } }
            try refuseEmpty("\(n.name) (\(n.op))", read + given.map { (name: n.name, shape: try $0.shape(sizes)) }, what: what)
            if given.count == 1 { types[n.name] = given[0] }
        }
    }
}
