import CoreAI
import Foundation

/// **A block's declaration**: what its client writes (per-row tensors, bindings, units, steps, builds, forms,
/// groups, passes) and the ANE's share.
extension Block {
    /// A per-row tensor: `width` values of `type` a row, every row of the block. `next`: a stream, two buffers in turn, the
    /// outputs named `next` writing the other, swapped after a pass that wrote it. `factor`: the per-row tensor its true
    /// values are multiplied by (`values`). `rows`: fewer rows than the block's, for a pass over its first rows alone (its
    /// calls rounded up to 64 within them).
    public struct Rows: Sendable {
        public var name: String
        public var width: Int
        public var type: NDArray.ScalarType
        public var next: String?
        public var factor: String?
        /// Its own rows, not the block's (a cache's); `apart`: in buffers of its own (`Stage.Place.apart`), what a stage's
        /// last call writes.
        public var rows: Int?
        public var apart: Bool
        /// The steps' values (`values`): its element and its factor the engine's, told by the Flow steps (`Block.flowing`).
        public internal(set) var values = false
        /// **Mixed** (`Declaration.beside`): an ANE's step reads or writes it, so that its ANE's rows are f16 under the
        /// guard — under their factor `neuralFactor` where they have one — and its GPU's in the GPU's format: one buffer,
        /// two bytes a value both ways.
        public internal(set) var mixed = false
        public internal(set) var neuralFactor: String?
        public init(_ name: String, width: Int, _ type: NDArray.ScalarType, next: String? = nil, factor: String? = nil, rows: Int? = nil,
                    apart: Bool = false) {
            self.name = name; self.width = width; self.type = type; self.next = next; self.factor = factor; self.rows = rows; self.apart = apart
        }
        /// **A per-row tensor of the Flow steps' values**: `width` values a row, in the element of the GPU's format; under
        /// the guard, with a factor `<name>_factor` (its stream's other buffer's, `<next>_factor`) where a step writes it
        /// a value kept under its factors and no step reads it whole (`Block.flowing`). `rows`: its own (rows the CPU sets
        /// aside, fewer than the block's), its factor's the same.
        public static func values(_ name: String, width: Int, next: String? = nil, rows: Int? = nil) -> Rows {
            var r = Rows(name, width: width, .float16, next: next, rows: rows)
            r.values = true
            return r
        }
        var rowBytes: Int { width * Layout.element(type) }
    }

    /// What an argument is bound to: the call's rows of a per-row tensor, or of a stream's other buffer; a per-row tensor
    /// from row 0; a tensor whole; row `i` of a tensor, a row being the argument's bytes rounded to a page.
    public enum Bind: Sendable, Equatable {
        case rows(String), next(String), whole(String), tensor(String), row(String, Int)
    }

    /// Which unit computes a step: `either`, the ANE on its units and the GPU past them; `gpu`, the GPU on every row.
    public enum Unit: Sendable, Equatable {
        case either, gpu
    }

    /// A step: its function computes each row alone (`either` unit: the ANE on its units, the GPU past them), or is the
    /// GPU's on every row (it reads across rows, or what the ANE cannot run); every call of a step after the step before's.
    public struct Step: Sendable {
        public var name: String
        public var unit: Unit
        public var whole: Set<String>
        public var bind: [String: Bind]
        /// The step has a tapped form (`Build.tapped`): a function that writes more, for a check listening inside the block.
        public var taps: Bool
        /// The step written in the engine's vocabulary (`Aicode.Flow`), whose module the engine makes (`Block.flowing`).
        public var body: @Sendable (Aicode.Flow) throws -> Void
        public init(_ name: String, on unit: Unit = .either, whole: Set<String> = [], bind: [String: Bind] = [:], taps: Bool = false,
                    _ body: @escaping @Sendable (Aicode.Flow) throws -> Void) {
            self.name = name; self.unit = unit; self.whole = whole; self.bind = bind; self.taps = taps; self.body = body
        }
    }

    /// **An edge written in Flow** (`Declaration.flowEdges`): a function the loop calls apart from a pass (`call`) — the
    /// stream's entry, its exit, a block's modulation —, its module the engine's, emitted in the GPU's format of the block
    /// as its steps are (`Block.flowing`), over `rows` rows. `form`: the form of the groups it is called within (`run`'s
    /// `before`, or `call`'s `group`), their weights read by their names; `bind`: its arguments' bindings, as a step's.
    /// The GPU's alone. Its writes to the steps' values tell nothing of their factors: under the guard, a value it writes
    /// is held as the steps hold it (`Aicode.Flow.write`).
    public struct Edge: Sendable {
        public var name: String
        public var rows: Int
        public var form: String?
        public var bind: [String: Bind]
        public var body: @Sendable (Aicode.Flow) throws -> Void
        public init(_ name: String, rows: Int, form: String? = nil, bind: [String: Bind] = [:], _ body: @escaping @Sendable (Aicode.Flow) throws -> Void) {
            self.name = name; self.rows = rows; self.form = form; self.bind = bind; self.body = body
        }
    }

    /// What a function is built for: its rows (a call's, a unit's; an edge's 0), its unit.
    public struct Build: Sendable {
        public let rows: Int
        /// A tapped run's function of a step that taps (`Step.taps`): the module writes what the check listens to.
        public let tapped: Bool
        /// The ANE's function: a step's of either unit (`Unit.either`) at its unit's rows; false, the GPU's. The two differ on int8 codes: the GPU's products int8 ×
        /// int8 on the codes by pieces, the ANE's q64 on its copy `[in, out]` (`SharedWeights`).
        public let neural: Bool
        /// **A GPU's function beside the ANE in another format** (`Declaration.beside`): the rows of its call the ANE holds
        /// (`rows`), and of the pass (`whole`), each mixed tensor's first ones in f16 under the guard (`Aicode.Flow.Beside`).
        /// Nil: none, or the same format.
        public let beside: Beside?
        public struct Beside: Sendable, Hashable { public let rows: Int, whole: Int }
        public init(rows: Int, tapped: Bool = false, neural: Bool = false, beside: Beside? = nil) {
            self.rows = rows; self.tapped = tapped; self.neural = neural; self.beside = beside
        }
    }

    public struct Form: Sendable {
        public var name: String
        public var steps: [Step]
        public var bind: [String: Bind]
        /// A step's module, made at the block's opening from the arguments as it binds them (`Block.flowing`).
        var module: @Sendable (_ step: String, _ build: Build) throws -> Aicode.Module
        public init(_ name: String, steps: [Step], bind: [String: Bind] = [:]) {
            self.name = name; self.steps = steps; self.bind = bind
            module = { step, _ in preconditionFailure("\(name).\(step): a step's module before the block opens") }
        }
        /// **What its calls past a pass's frontier read** (`Pass.frontier`) in place of what those before it do: another
        /// weight of the group, another tensor, by the name the steps read the first under. The two ranges run the same
        /// functions, so what the second reads is laid as the first's (`Block.flowing` refuses it otherwise); a product's
        /// scales, target and low-rank factors follow its weight (`beyond(_:)`). None: a form of one range.
        public var beyond: [String: String] = [:]
        /// Where its calls over `p` stop and start again: nil, a form of one range.
        func frontier(_ p: Pass?) -> Int? { beyond.isEmpty ? nil : p?.frontier }
        /// What argument `name` of its functions is bound as in a call past the frontier.
        func beyond(_ name: String) -> String {
            if beyond.isEmpty { return name }
            if let b = beyond[name] { return b }
            if let products = Aicode.Flow.targeted(name) { return Aicode.Flow.target(products.map { beyond[$0] ?? $0 }) }
            for part in ["_scale", "_down", "_up"] where name.hasSuffix(part) {
                if let b = beyond[String(name.dropLast(part.count))] { return b + part }
            }
            return name
        }
        /// Each step's context, by its name, the arguments as the block binds them (`Block.flowing`).
        var contexts: [String: Aicode.Flow.Context] = [:]
        /// A step's context in a GPU's function beside the ANE in another format (`Build.beside`).
        var beside: (@Sendable (_ step: String, _ b: Build.Beside) -> Aicode.Flow.Context)?
        var shared: Bool { steps.contains { $0.unit == .either } }
    }

    /// `held`: weights of the group kept whatever B (residents named `<group>.<name>`), bound by their own names in the
    /// group's calls — a `run`'s, or an edge's outside one (`call(_:group:)`): what a loop reads once, before its cycles.
    /// Their recipes, as the group's weights', by their use in a Flow edge within the form (`Recipe.used`), their products'
    /// targets among them.
    /// `forms`: the forms it runs, each over the passes that serve it (`Pass.forms`): one; or several, where passes of
    /// other computations read the same weights (a prefix's keys and values once, then a target's rows over them), its
    /// weights declared, laid and counted once under B. Within a run or an edge's call it is narrowed to the form in play
    /// (`narrowed`), its `form`.
    public struct Group: Sendable {
        public var name: String
        public var forms: [String]
        public var weights: [Weights.Entry]
        public var held: [Weights.Entry]
        /// Its form: its first, the one in play once narrowed.
        public var form: String { forms[0] }
        public init(_ name: String, form: String, weights: [Weights.Entry], held: [Weights.Entry] = []) {
            self.init(name, forms: [form], weights: weights, held: held)
        }
        public init(_ name: String, forms: [String], weights: [Weights.Entry], held: [Weights.Entry] = []) {
            precondition(!forms.isEmpty && Set(forms).count == forms.count, "\(name): its forms \(forms)")
            self.name = name; self.forms = forms; self.weights = weights; self.held = held
        }
        /// The group as form `f` runs it.
        func narrowed(to f: String) -> Group {
            precondition(forms.contains(f), "\(name): no form \(f) among \(forms)")
            var g = self
            g.forms = [f]
            return g
        }
    }

    /// `forms`: the forms whose groups run over it (nil: every form), the only ones built at its calls' rows.
    public struct Pass: Sendable {
        public var name: String
        public var rows: Range<Int>
        public var shareable: Range<Int>?
        /// The rows past which no call of the pass reaches (the per-row tensors it touches hold that many): nil, the
        /// block's. What a form reads whole follows, or `keys` (`Declaration.reach`).
        public var limit: Int?
        /// **The rows its forms read whole** (`reach`: an attention's keys), within `limit`; nil, `limit`. Apart from it: a call
        /// past the keys computes rows no one reads, a call cut short at them would be a height of its own, one function more.
        public var keys: Int?
        public var bind: [String: Bind]
        public var forms: Set<String>?
        /// **The row a form of two ranges reads other weights from** (`Form.beyond`): no call of it crosses it, each computes
        /// rows of one range (`Block.calls`); the ANE's rows are before it. A form of one range is called over it as over
        /// any row.
        public var frontier: Int?
        public init(_ name: String, rows: Range<Int>, shareable: Range<Int>? = nil, limit: Int? = nil, keys: Int? = nil, bind: [String: Bind] = [:],
                    forms: Set<String>? = nil, frontier: Int? = nil) {
            precondition(shareable.map { $0.lowerBound == rows.lowerBound && $0.upperBound <= rows.upperBound } ?? true,
                         "\(name): the ANE's rows from the pass's first")
            precondition(limit.map { $0 >= rows.upperBound } ?? true, "\(name): a limit under the pass's rows")
            precondition(keys.map { $0 >= rows.upperBound && $0 <= limit ?? $0 } ?? true, "\(name): keys under the pass's rows or past its limit")
            precondition(frontier.map { rows.contains($0) && $0 >= shareable?.upperBound ?? $0 } ?? true, "\(name): a frontier outside the pass's rows or inside the ANE's")
            self.name = name; self.rows = rows; self.shareable = shareable; self.limit = limit; self.keys = keys; self.bind = bind; self.forms = forms
            self.frontier = frontier
        }
        func serves(_ f: Form) -> Bool { forms?.contains(f.name) ?? true }
    }

    public struct Declaration: Sendable {
        public var name: String
        /// Everything the declaration was made from, for what a block works out once to be read again (`Kept`): said by who
        /// draws it whole (`GraphBlock.declaration`) and never by who changes it after. Nil, nothing of it is kept.
        public internal(set) var identity: [String]?
        /// Every per-row tensor's rows: the calls' rows never pass them.
        public var rows: Int
        public var perRow: [Rows] = []
        /// The tensors no file holds and no row indexes; one an ANE's step reads becomes a surface at its signature's shape.
        public var tensors: [Stage.Tensor] = []
        public var residents: [Weights.Entry] = []
        public var groups: [Group] = []
        /// The loop's use of the groups: each of `once` in turn, then `cycle` over and over (`Stage`).
        public var once: [String] = []
        public var cycle: [String] = []
        /// The group whose layout the ring's slots take (`Stage.Declaration.slot`); nil, the layout most groups share (`slot`).
        public var slot: String? = nil
        /// Whether a pass may be cut into calls of fewer rows (B too tight for one): not where a function computes across
        /// every row of the pass it writes (a layer's own attention).
        public var cuts = true
        /// **The calls' heights the block plans at** (`Block.heights`): every one its passes allow, the tallest that holds
        /// taken and climbed to in flight (`chosen`); or one alone (`fixed`: calls of at most that many rows, nil a call a
        /// pass), never left — a check comparing runs bit for bit, which two heights round apart (two forms of a
        /// function, two kernels: a transformer's attention at 4128 rows, its first turn in calls of 832 rows and the next in one,
        /// one bf16 unit apart on 229 281 values of 15.85 M, on the mini).
        public var calls: Calls = .chosen
        public enum Calls: Sendable, Equatable { case chosen, fixed(Int?) }
        public var forms: [Form] = []
        public var passes: [Pass] = []
        public var edges: [String: @Sendable (Build) throws -> Aicode.Module] = [:]
        /// The edges written in Flow (`Edge`), their modules the engine's: `edges` once the block is told (`flowing`).
        public var flowEdges: [Edge] = []
        /// Passes may be run tapped (`run`'s `tapped`): the functions of the steps that tap are built in both forms, and the
        /// calls over every row of a pass the GPU's alone, at their own heights.
        public var tapped = false
        /// Its stage's readings kept on this Mac (`Stage.Declaration.keepsReadings`).
        var keepsReadings = true
        /// **The arithmetic of the GPU's functions of the forms written in Flow** (`Form.init(_:steps:bind:)`): plain in
        /// the file's format, or under the guard; the ANE's always under the guard, on its copy of the codes. The client's
        /// word until the plan chooses it.
        public var emission: Aicode.Flow.Emission? = nil
        /// **The ANE beside a GPU in another format** (`Block.flowing`): the GPU in the plain emission, the ANE under the
        /// guard on its rows of the mixed tensors (`Rows.mixed`), its own weights where the GPU's differ (`ane.<name>`).
        public internal(set) var beside = false
        /// The per-row tensors a step of either unit reads or writes, and the weights it reads, as its trace tells them
        /// (`Block.told`).
        var touched: Set<String> = []
        /// The weights the ANE's steps read, by form ("" the residents'): two forms' weights of one name are two weights.
        var neuralWeights: [String: Set<String>] = [:]
        /// **The float products the ANE reads from its own copy** beside a GPU in another format, by form (`copied`): bf16
        /// `[in, out]` on the GPU, f16 in its copy, written a stretch at a time as the codes' are (`Block.copy`).
        var neuralCopies: [String: Set<String>] = [:]
        /// **The low-rank factors the ANE reads from its own copy** beside a GPU in another format, by tensor
        /// (`<group>.<product>_down`, `_up`): bf16 on the GPU, balanced by `LowRank.write`, rounded to f16 in its copy a
        /// block at a time, as a float product is (`Block.copy`).
        var neuralFactors: Set<String> = []
        /// Whether form `form`'s weight `w` is a float product the ANE reads from its copy (a name may be codes in another).
        func copied(_ form: String, _ w: String) -> Bool { neuralCopies[form]?.contains(w) ?? false }
        /// **The weights the ANE reads under names of their own** beside a GPU in another format (a gain in f16 beside the
        /// GPU's bf16): the GPU's name, the ANE's (`ane.<name>`).
        var neuralNames: [String: String] = [:]
        public init(_ name: String, rows: Int) { self.name = name; self.rows = rows }

        /// The forms its groups run, by name: the only ones built.
        var used: [Form] {
            let byName = Dictionary(uniqueKeysWithValues: forms.map { ($0.name, $0) })
            return Set(groups.flatMap(\.forms)).sorted().map { byName[$0]! }
        }
        /// **The forms the ANE computes**: those used whose steps it may take (`Form.shared`) and that a pass with rows to
        /// share serves — a form only over passes the GPU's alone builds no function of the ANE's.
        var neuralForms: [Form] { used.filter { f in f.shared && passes.contains { $0.shareable != nil && $0.serves(f) } } }
        /// The rows the ANE may share: the tallest pass's shareable rows where a form used is shared, else 0 — and 0 where
        /// the Flow forms are emitted plain and the ANE has no side of its own beside them (`beside`): it computes f16 alone.
        var shareable: Int {
            if case .plain? = emission, !beside { return 0 }
            return used.contains(where: \.shared) ? passes.compactMap(\.shareable).map(\.count).max() ?? 0 : 0
        }
    }

    /// The ANE's share: none; a control's rows (0, the GPU alone); found in flight.
    public enum Share: Sendable, Equatable { case gpu, told(Int), inFlight }
}

extension Block.Declaration {
    /// **The rows form `f` reads whole** of a per-row tensor of the block's rows (its first: an attention's own keys):
    /// the most keys of the passes it serves (`Pass.keys`, else its limit), its functions one shape over them all — a pass's own keys
    /// at its rows beside a longer pass's, where its form serves it alone.
    public func reach(_ f: Block.Form) -> Int { passes.filter { $0.serves(f) }.map { $0.keys ?? $0.limit ?? rows }.max() ?? rows }
}
