import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    /// **Where each boundary of a DiT's check is read** (`ModelManifest.DiTCheck.boundaries`): a group of the cycle, the
    /// stream after it; a place of rows, its rows after the edge that writes it; a place of values, after the evaluation;
    /// an edge, the stream after it. The rows read are the reference's (its values over its last axis); `text`, the text's
    /// rows a stream holds after the latent's, which the reference writes first (`textFirst`); `order`, where the stream holds
    /// the rows of a DiT on a clock, in the reference's order (`GraphDiT.Clock.published`). Over a prefix (`over`),
    /// each in both passes (`ModelManifest.DiTCheck.Prefix`): the prefix's rows, then the target's.
    final class Boundaries: @unchecked Sendable {
        /// `edge`: the tensors of the edge computed before a group of the cycle (its modulation), read after it.
        enum Place: Equatable { case stream, rows(String), values(String), edge(String) }
        enum Part: String { case text, pictures }
        /// A DiT over a prefix: its rows, the encoder's rows that are a picture's slots.
        struct Over { let prefix: GraphDiT.Prefix; let slots: [Bool] }
        private struct Wanted {
            let name: String, graph: String, place: Place, count: Int
            /// Over a prefix: the item of the part run once (nil: none), the prefix's rows kept.
            let once: String?, part: Part?
        }
        private let wanted: [Wanted]
        private let text: Int?
        private let order: [Range<Int>]?
        private let over: Over?
        private var read: [String: [Float]] = [:], prefixRead: [String: [Float]] = [:]

        init(_ pairs: [[String]], reference: SafeTensors, dit: GraphDiT, text: Int? = nil, order: [Range<Int>]? = nil, over: Over? = nil) throws {
            (self.text, self.order, self.over) = (text, order, over)
            wanted = try pairs.map { pair in
                guard pair.count == 2 || (over != nil && pair.count <= 4) else {
                    throw ProgramError("a boundary is an oracle's name and a graph's (over a prefix, its part run once's, its rows): \(pair)")
                }
                let once = over == nil ? nil : pair.count > 2 ? (pair[2].isEmpty ? nil : pair[2]) : pair[1]
                let part = try pair.count > 3 ? Part(rawValue: pair[3]) ?? { throw ProgramError("\(pair[0]): no rows \(pair[3])") }() : nil
                let place = try Self.place(pair[1], dit.block.declaration, cycle: dit.drawn.cycle)
                return Wanted(name: pair[0], graph: pair[1], place: place, count: reference.tensors[pair[0]]?.shape.reduce(1, *) ?? 0, once: once, part: part)
            }
        }

        /// **Where the graph's name `graph` is read** in a DiT of `declaration` whose cycle runs `cycle`.
        static func place(_ graph: String, _ declaration: Block.Declaration, cycle: [String]) throws -> Place {
            if cycle.contains(graph) { return .stream }
            if graph.hasPrefix(Self.edgeOf), cycle.contains(String(graph.dropFirst(Self.edgeOf.count))) { return .edge(String(graph.dropFirst(Self.edgeOf.count))) }
            if declaration.perRow.contains(where: { $0.name == graph }) { return .rows(graph) }
            if declaration.tensors.contains(where: { $0.name == graph && $0.values != nil }) { return .values(graph) }
            if declaration.flowEdges.contains(where: { $0.name == graph }) { return .stream }
            throw ProgramError("\(graph) is neither a group of the cycle, an edge nor a place of the DiT")
        }

        /// A boundary named `edge:<group>`: the edge computed before that group, its tensors one after the other.
        static let edgeOf = "edge:"

        /// What the walk has just passed (`once`: in the part run once): the boundaries of a group or of an edge, read.
        func passed(_ item: GraphBlock.Item, once: Bool, _ dit: GraphDiT) async {
            let at: String
            switch item {
            case .group(let g): at = g
            case .edge(let e): at = e
            default: return
            }
            if let over {
                let (p, s) = (over.prefix.rows, over.prefix.height * over.prefix.width)
                for b in wanted where (once ? b.once : b.graph) == at {
                    let place: String
                    switch b.place {
                    case .stream: place = dit.drawn.stream.name
                    case .rows(let r): place = r
                    case .values, .edge: continue
                    }
                    if once { prefixRead[b.name] = await dit.block.values(place, rows: 0..<p) } else { read[b.name] = await dit.block.values(place, rows: 0..<s) }
                }
                return
            }
            guard !once else { return }
            for b in wanted where (b.graph == at || b.place == .edge(at)) && b.count > 0 {
                switch b.place {
                case .stream: read[b.name] = await stream(b.count, dit)
                case .rows(let p): read[b.name] = await rows(p, b.count, dit)
                case .values: break
                case .edge(let group):
                    let tensors = dit.drawn.edgeTensors(of: group)
                    guard !tensors.isEmpty, b.count % tensors.count == 0 else { continue }
                    var values: [Float] = []
                    for t in tensors { values += await dit.block.values(tensor: t, count: b.count / tensors.count) }
                    read[b.name] = values
                }
            }
        }

        /// Everything read, the places of values read now, after the evaluation; over a prefix, each boundary's rows joined
        /// as the reference writes them.
        func after(_ dit: GraphDiT) async -> [String: [Float]] {
            for b in wanted where b.count > 0 {
                guard case .values(let p) = b.place else { continue }
                guard over != nil, let once = b.once, once != b.graph else { read[b.name] = await dit.block.values(tensor: p, count: b.count); continue }
                read[b.name] = await dit.block.values(tensor: p, count: b.count / 2) + dit.block.values(tensor: once, count: b.count / 2)
            }
            guard let over else { return read }
            let picture = over.prefix.spans.flatMap { span in (span.start..<span.end).map { _ in !span.isText } }
            func kept(_ rows: [Float], _ which: (Int) -> Bool) -> [Float] {
                let width = rows.count / max(over.prefix.rows, 1)
                return (0..<over.prefix.rows).filter(which).flatMap { rows[($0 * width)..<(($0 + 1) * width)] }
            }
            var joined: [String: [Float]] = [:]
            for b in wanted {
                if case .values = b.place { joined[b.name] = read[b.name]; continue }
                let (prefix, target) = (prefixRead[b.name], read[b.name])
                switch b.part {
                case .text?: joined[b.name] = prefix.map { kept($0, { !picture[$0] }) }
                case .pictures?: joined[b.name] = prefix.flatMap { p in target.map { kept(p, { picture[$0] }) + $0 } }
                case nil: joined[b.name] = b.once == nil ? target : prefix.flatMap { p in target.map { p + $0 } }
                }
            }
            return joined
        }

        /// **The reference's values a boundary is judged against**, over a prefix: the text's rows at the encoder's rows
        /// that are no slot; the target's alone, the reference's last rows (the part run once writes no stream there).
        func oracle(_ name: String, _ values: [Float]?) -> [Float]? {
            guard let over, let values, let b = wanted.first(where: { $0.name == name }) else { return values }
            let width = values.count / max(over.slots.count, 1)
            if b.part == .text, values.count == over.slots.count * width {
                return GraphDiT.Prefix.spoken(FloatTensor([over.slots.count, width], floats: values), slots: over.slots).floats
            }
            let s = over.prefix.height * over.prefix.width, rows = over.prefix.rows + s
            if b.part == nil, b.once == nil, !isValues(b), values.count % rows == 0 {
                return Array(values.suffix(values.count / rows * s))
            }
            return values
        }

        /// The label a boundary is said under: the target's rows alone, said.
        func label(_ name: String) -> String {
            guard over != nil, let b = wanted.first(where: { $0.name == name }), b.part == nil, b.once == nil, !isValues(b) else { return name }
            return name + " (target)"
        }

        private func isValues(_ b: Wanted) -> Bool { if case .values = b.place { true } else { false } }

        private func rows(_ place: String, _ count: Int, _ dit: GraphDiT) async -> [Float]? {
            guard let width = dit.block.declaration.perRow.first(where: { $0.name == place })?.width, count % width == 0 else { return nil }
            return await dit.block.values(place, rows: 0..<(count / width))
        }

        /// The stream's rows in the reference's order: the text's first where it writes them so.
        private func stream(_ count: Int, _ dit: GraphDiT) async -> [Float]? {
            let place = dit.drawn.stream.name
            guard let text else { return await rows(place, count, dit) }
            guard let width = dit.block.declaration.perRow.first(where: { $0.name == place })?.width, count % width == 0, count / width > text else { return nil }
            if let order {
                guard order.reduce(0, { $0 + $1.count }) == count / width else { return nil }
                var out: [Float] = []
                for rows in order where !rows.isEmpty { out += await dit.block.values(place, rows: rows) }
                return out
            }
            let latent = count / width - text
            return await dit.block.values(place, rows: latent..<(latent + text)) + dit.block.values(place, rows: 0..<latent)
        }
    }
}
