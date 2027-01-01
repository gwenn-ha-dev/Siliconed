import Foundation

/// **The form an answer is held to while it is written**: at each token, only those that carry it on are picked from (`Reader.pick`).
///
///     form ──▶ `Reader(form)` ──▶ `pick(scores, bytes)`: the best token the form lets through ──▶ `ended`: nothing may follow
///
///   - **A regular form**: an answer nests to a depth known ahead, so that a set of places in it is all there is to hold.
///   - **Read in bytes**: a token may end inside a character, or run over the end of a field into the next.
///   - **It holds the form, not the choice**: among what is allowed, the pick stays the writer's.
///   - **JSON as the examples are written**, a space after each colon and comma: one way to write it, the one the writer was shown.
package indirect enum AnswerForm: Codable, Sendable, Equatable {
    /// These bytes.
    case word(String)
    /// A string of the writer's own, its quotes included.
    case text
    case whole, number
    case then([AnswerForm])
    case one([AnswerForm])
    /// Any number of times, none included.
    case many(AnswerForm)
    /// Any of these, in any order, **each once at most**: free to come back, a field wanted in vain was written over and over, until the guard
    /// against repetitions cut the answer in the middle of it.
    case any([AnswerForm])

    /// One of `values`, in quotes.
    package static func names(_ values: [String]) -> AnswerForm { .one(values.map { .word(Assistant.json($0)) }) }
    package static let null = AnswerForm.word("null"), bool = AnswerForm.one([.word("true"), .word("false")])
    package static func maybe(_ form: AnswerForm) -> AnswerForm { .one([form, null]) }
    /// `[…]`, of `form`, with none or several.
    package static func list(_ form: AnswerForm) -> AnswerForm {
        .one([.word("[]"), .then([.word("["), form, .many(.then([.word(", "), form])), .word("]")])])
    }
    /// An object of these fields, all of them, in this order.
    package static func object(_ fields: [(String, AnswerForm)]) -> AnswerForm {
        .then([.word("{")] + fields.enumerated().flatMap { i, f in [.word((i == 0 ? "" : ", ") + "\"\(f.0)\": "), f.1] } + [.word("}")])
    }
    /// `first`, then any of `fields`, in any order.
    package static func object(first: [(String, AnswerForm)], any fields: [(String, AnswerForm)]) -> AnswerForm {
        guard !fields.isEmpty, case .then(let parts) = object(first) else { return object(first) }
        return .then(parts.dropLast() + [.any(fields.map { .then([.word(", \"\($0.0)\": "), $0.1]) }), .word("}")])
    }
}

extension AnswerForm {
    /// Where an answer has come to in its form.
    package struct Reader {
        /// From a place, by a byte of `low...high`, to another.
        private struct Step { let low: UInt8, high: UInt8, to: Int }
        private var steps: [[Step]] = []
        /// From a place to another by no byte: `once`, the bit of what is written once at most from there; `afresh`, none of them written yet.
        private struct Jump { let to: Int; var once: UInt32 = 0, afresh = false }
        private var free: [[Jump]] = []
        private var last = 0
        /// A place, and what of its `any` is written: one alone at a time, no form holding an `any` inside another.
        private struct Place: Equatable { var at: Int, written: UInt32 = 0 }
        /// Every place the answer may be at.
        private var places: [Place] = []

        package init(_ form: AnswerForm) {
            let start = place()
            last = add(form, from: start)
            places = closed([Place(at: start)])
        }

        /// The form is complete, and nothing carries it on.
        package var ended: Bool { complete && places.allSatisfy { steps[$0.at].isEmpty } }
        /// The answer may stop here.
        package var complete: Bool { places.contains { $0.at == last } }

        /// Whether `bytes` carry the answer on.
        package func accepts(_ bytes: some Sequence<UInt8>) -> Bool { !after(bytes).isEmpty }
        package mutating func read(_ bytes: some Sequence<UInt8>) { places = after(bytes) }

        /// **The best of `scores` whose bytes carry the answer on**, the first of equals; `nil` when none does. The first byte alone sets most of
        /// the vocabulary aside.
        package func pick(_ scores: [Float], bytes: (Int) -> UnsafeBufferPointer<UInt8>) -> Int? {
            var first = [Bool](repeating: false, count: 256)
            for p in places { for s in steps[p.at] { for b in s.low...s.high { first[Int(b)] = true } } }
            var best: Int?
            for i in scores.indices where best == nil || scores[i] > scores[best!] {
                let b = bytes(i)
                guard let head = b.first, first[Int(head)], accepts(b) else { continue }
                best = i
            }
            return best
        }

        private func after(_ bytes: some Sequence<UInt8>) -> [Place] {
            var now = places
            for b in bytes {
                var next: [Place] = []
                for p in now {
                    for s in steps[p.at] where s.low <= b && b <= s.high {
                        let to = Place(at: s.to, written: p.written)
                        if !next.contains(to) { next.append(to) }
                    }
                }
                if next.isEmpty { return [] }
                now = closed(next)
            }
            return now
        }

        private func closed(_ from: [Place]) -> [Place] {
            var all = from, i = 0
            while i < all.count {
                let p = all[i]
                for jump in free[p.at] where p.written & jump.once == 0 {
                    let to = Place(at: jump.to, written: jump.afresh ? 0 : p.written | jump.once)
                    if !all.contains(to) { all.append(to) }
                }
                i += 1
            }
            return all
        }

        private mutating func place() -> Int { steps.append([]); free.append([]); return steps.count - 1 }

        /// `form` laid from the place `from`: the place it ends at.
        private mutating func add(_ form: AnswerForm, from: Int) -> Int {
            func digits(_ r: inout Reader, _ at: Int) -> Int {
                let to = r.place()
                r.steps[at].append(.init(low: 0x30, high: 0x39, to: to))
                r.steps[to].append(.init(low: 0x30, high: 0x39, to: to))
                return to
            }
            switch form {
            case .word(let word):
                var at = from
                for b in word.utf8 { let to = place(); steps[at].append(.init(low: b, high: b, to: to)); at = to }
                return at
            case .text:
                let inside = place(), escaped = place(), end = place()
                steps[from].append(.init(low: 0x22, high: 0x22, to: inside))
                for (low, high) in [(0x20, 0x21), (0x23, 0x5B), (0x5D, 0xFF)] as [(UInt8, UInt8)] { steps[inside].append(.init(low: low, high: high, to: inside)) }
                steps[inside].append(.init(low: 0x5C, high: 0x5C, to: escaped))
                for b in "\"\\/bfnrt".utf8 { steps[escaped].append(.init(low: b, high: b, to: inside)) }
                var at = escaped
                for i in 0..<5 {
                    let to = i == 4 ? inside : place()
                    for (low, high) in i == 0 ? [(0x75, 0x75)] : [(0x30, 0x39), (0x41, 0x46), (0x61, 0x66)] as [(UInt8, UInt8)] { steps[at].append(.init(low: low, high: high, to: to)) }
                    at = to
                }
                steps[inside].append(.init(low: 0x22, high: 0x22, to: end))
                return end
            case .whole: return digits(&self, from)
            case .number:
                let whole = digits(&self, from), point = place(), end = place()
                steps[whole].append(.init(low: 0x2E, high: 0x2E, to: point))
                let decimals = digits(&self, point)
                free[whole].append(Jump(to: end)); free[decimals].append(Jump(to: end))
                return end
            case .then(let forms): return forms.reduce(from) { add($1, from: $0) }
            case .one(let forms):
                let end = place()
                for f in forms {
                    let start = place()
                    free[from].append(Jump(to: start))
                    let to = add(f, from: start)
                    free[to].append(Jump(to: end))
                }
                return end
            case .many(let form):
                let start = place(), end = place()
                free[from].append(Jump(to: start))
                let to = add(form, from: start)
                free[to].append(Jump(to: start)); free[start].append(Jump(to: end))
                return end
            case .any(let forms):
                precondition(forms.count <= 32)
                let start = place(), end = place()
                free[from].append(Jump(to: start, afresh: true))
                for (i, form) in forms.enumerated() {
                    let one = place()
                    free[start].append(Jump(to: one, once: 1 << i))
                    let to = add(form, from: one)
                    free[to].append(Jump(to: start))
                }
                free[start].append(Jump(to: end, afresh: true))
                return end
            }
        }
    }
}
