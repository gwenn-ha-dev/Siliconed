import Foundation
import os
import CoreAI
import SiliCore

// **A LoRA, read in its published file and added beside the products it names** — never merged into the weights.
//
//     a LoRA's file ─ LoRAFile ─ its modules (down [rank, in], up [out, rank], alpha) by the DiT's module name
//     the stack of a request ─ LoRAStack ─ each product's factors, every module landing on it side by side
//     a family's function ─ Aicode.Block.lowRank ─ y + (x · down) · up, beside the product
//
// A module is named as the DiT's published file names its weight, without `.weight`: that is what the trainers write
// (`diffusion_model.<module>.lora_A.weight`), so a LoRA's file and a family's DiT meet on one name with no table
// between them. **What a family adapts is what its DiT adapts** (`FamilyTraits.loraModules`): a module believed adapted
// that is not yields a plausible, wrong image, so a file naming one is refused.
//
// **A difference of bias** (`<module>.diff_b`, `[out]`: what a LoRA converted to a pruned DiT's modulation leaves constant)
// is summed into the product's bias as the DiT's file is read (`LoRAStack.biased`), its strength alone its scale, as
// ComfyUI does. Merged, where the factors are not: a bias is no codes, and the sum is made in f32.
//
// **Beside, not merged** (`SiliCore.LowRank`, measured): merged into int8 codes, most of a
// published LoRA's change lies under a quantization step and is rounded away whole; merged into bf16, half of the
// products measured lose 63 to 95 % of it. One path for both versions, as the former engine had it.
//
// **How a family branches it**, in its DiT:
//   - its graph names every module with its shape, and where it lands when it is not a weight of the file itself
//     (`FamilyTraits.loraModules`, `Shape.product`, `Shape.row`: a third of a fused `qkv`, a module under the traced
//     code's name);
//   - for each product a LoRA may adapt (`LoRAProduct`: the function's argument, the file's key), its function gains two
//     arguments, `<argument>_down` `[in, R]` and `<argument>_up` `[R, out]`, and computes `b.lowRank(y, x, down:, up:)`
//     after the product, x as the product reads it before any rotation of the codes (the factors are in the
//     model's own basis); R the same for every layer the function is called on (`ranks`, a `LowRank.Layout` an
//     argument: modules landing on disjoint equal bands of a fused product's rows, a block of the rank a band), none when
//     the stack adapts none of them: the function as it is, no argument added. A function with a path is another asset:
//     its name says the ranks;
//   - its stage declares their tensors (`LoRAStack.tensors`, a prefix a layer), held all along: a rank of 32 on a
//     6-billion transformer is ~150 MB in f16, what P counts as any tensor; and fills them (`write`, through
//     `Stage.pointer`) before the first call.

// The formats read, the ones the trainers of these families write:
//
//   - `<prefix><module>.lora_A.weight` / `.lora_B.weight` (PEFT; DiffSynth's `.lora_A.default.weight`, the adapter's
//     name inside), and `.lora_down.weight` / `.lora_up.weight` with `.alpha` (kohya's names), under
//     `diffusion_model.`, `transformer.` or nothing;
//   - kohya's flat names, `lora_unet_<module with every dot an underscore>`: resolved against the family's modules.
//
// **The scale is `alpha / rank`**: the module's `.alpha` tensor, else PEFT's `lora_alpha` in the file's metadata
// (`lora_adapter_metadata`, as diffusers' loader reads it), else `alpha = rank` — a scale of 1, what diffusers'
// `get_peft_kwargs` takes for a file that says nothing.
// Refused by name: a weight's difference (`.diff`), LoKr, LoHa, DoRA, a text encoder's LoRA, a convolution's, PEFT's per-module ranks or alphas and rsLoRA.

/// One adapted module of one file.
package struct LoRAModule: Sendable, Equatable {
    /// The factors' keys in the file.
    package let down, up: String
    package let rank, inn, out: Int
    /// `alpha / rank`, 1 when the file has no alpha for the module.
    package let scale: Double
    /// The key of its difference of bias `[out]`, where the file has one.
    package var bias: String? = nil
}

/// **A LoRA's file, its modules by name.**
package final class LoRAFile {
    package let path: String
    package let map: MapWeights
    /// By the module's name as the file writes it, its prefix removed: dotted (`layers.0.attention.to_q`), or kohya's
    /// flat one (`blocks_0_self_attn_q_proj`) when `flat`.
    package let modules: [String: LoRAModule]
    package let flat: Bool
    /// **What the file says of itself** (`__metadata__` of its safetensors header), text by text: read once with the file.
    package let metadata: [String: String]

    static let prefixes = ["diffusion_model.", "transformer.", "model.diffusion_model."]
    static let flatPrefixes = ["lora_unet_", "lora_transformer_"]
    static let downSuffixes = [".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight"]
    /// The tensors of the adapters that are no plain LoRA: LoKr, LoHa, DoRA.
    static let otherKinds = ["lokr_", "hada_", "dora_scale"]
    /// Whether a tensor is an adapter's, applied or not: its file is judged as a LoRA, refused as one.
    static func adapts(_ key: String) -> Bool { downSuffixes.contains(where: key.hasSuffix) || otherKinds.contains(where: key.contains) }
    static let biasSuffix = ".diff_b"
    static let upSuffixes = [".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight"]

    /// **The words that call the LoRA, when its file states them** — nothing is guessed from its name:
    ///
    ///   - `modelspec.trigger_phrase` (the Stability model spec, what Civitai's trainer and kohya write when told one)
    ///     and `trigger_word` (Draw Things), commas between the words;
    ///   - kohya's `ss_tag_frequency`: the tags **every** image of a dataset was captioned with (its count in
    ///     `ss_dataset_dirs`) — the word the trainer put in front of each caption. Three a dataset at most, the
    ///     shortest first: a tag shared by chance (`1girl`) is not what the list is for.
    ///
    /// ai-toolkit's files state none (`training_info`, `software`): their words are on their publisher's page.
    package static func triggers(_ said: [String: String]) -> [String] {
        var words: [String] = []
        for key in ["modelspec.trigger_phrase", "trigger_word"] {
            words += (said[key] ?? "").split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        }
        func object(_ key: String) -> [String: Any] {
            (said[key].flatMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) } as? [String: Any]) ?? [:]
        }
        let datasets = object("ss_dataset_dirs")
        for (dataset, tags) in object("ss_tag_frequency").sorted(by: { $0.key < $1.key }) {
            guard let images = ((datasets[dataset] as? [String: Any])?["img_count"] as? NSNumber)?.intValue, images > 1,
                  let tags = tags as? [String: Any] else { continue }
            let everywhere = tags.filter { ($0.value as? NSNumber)?.intValue == images }.map { $0.key.trimmingCharacters(in: .whitespaces) }
            words += everywhere.sorted { ($0.count, $0) < ($1.count, $1) }.prefix(3)
        }
        var seen = Set<String>()
        return words.filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    /// **PEFT's `lora_alpha`, when the metadata carries the adapter's configuration** (`lora_adapter_metadata`, a JSON
    /// text whose keys diffusers prefixes with the component's name). `nil` without it; throws on what this reader
    /// does not apply (a rank or an alpha a module, rsLoRA, DoRA).
    static func adapterAlpha(_ metadata: [String: String], file: String) throws -> Double? {
        guard let text = metadata["lora_adapter_metadata"],
              let said = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] else { return nil }
        let config = Dictionary(said.map { (String($0.key.split(separator: ".").last ?? ""), $0.value) }) { a, _ in a }
        let patterned = ["rank_pattern", "alpha_pattern"].contains { !((config[$0] as? [String: Any])?.isEmpty ?? true) }
        if patterned || config["use_rslora"] as? Bool == true || config["use_dora"] as? Bool == true {
            throw EngineError.unsupportedLoRA(file: file, reason: .unsupportedKind)
        }
        return (config["lora_alpha"] as? NSNumber)?.doubleValue
    }

    package init(_ path: String) throws {
        self.path = path
        map = try MapWeights(path)
        metadata = (SafeTensors.header(path)?["__metadata__"] as? [String: Any])?.compactMapValues { $0 as? String } ?? [:]
        let file = (path as NSString).lastPathComponent
        let keys = map.keys
        // What is not a plain LoRA, said before anything else is read of it.
        for marker in Self.otherKinds + ["lora_te", "text_encoder"] where keys.contains(where: { $0.contains(marker) }) {
            throw EngineError.unsupportedLoRA(file: file, reason: .unsupportedKind)
        }
        var downs: [String: String] = [:], ups: [String: String] = [:], alphas: [String: String] = [:], biases: [String: String] = [:], unread: [String] = []
        for key in keys {
            if let s = Self.downSuffixes.first(where: key.hasSuffix) { downs[String(key.dropLast(s.count))] = key }
            else if let s = Self.upSuffixes.first(where: key.hasSuffix) { ups[String(key.dropLast(s.count))] = key }
            else if key.hasSuffix(".alpha") { alphas[String(key.dropLast(".alpha".count))] = key }
            else if key.hasSuffix(Self.biasSuffix) { biases[String(key.dropLast(Self.biasSuffix.count))] = key }
            else { unread.append(key) }
        }
        guard !downs.isEmpty else { throw EngineError.unsupportedLoRA(file: file, reason: .notALoRA) }
        // A difference of a whole weight (`.diff`), of the bias of a module it does not adapt (a norm's), a factor's bias: a
        // part of the change nothing here applies. Left out, the image is plausible and not the LoRA's.
        guard unread.isEmpty, Set(biases.keys).isSubset(of: downs.keys) else { throw EngineError.unsupportedLoRA(file: file, reason: .unsupportedKind) }
        guard Set(downs.keys) == Set(ups.keys), Set(alphas.keys).isSubset(of: downs.keys) else { throw EngineError.unsupportedLoRA(file: file, reason: .inconsistent) }
        let adapterAlpha = try Self.adapterAlpha(metadata, file: file)
        let isFlat = downs.keys.allSatisfy { name in Self.flatPrefixes.contains(where: name.hasPrefix) }
        var modules: [String: LoRAModule] = [:]
        for (stem, down) in downs {
            guard let up = ups[stem], let d = map.shape(down), let u = map.shape(up), d.count == 2, u.count == 2, d[0] == u[1], d[0] > 0,
                  map.reads(down), map.reads(up) else {
                throw EngineError.unsupportedLoRA(file: file, reason: .inconsistent)
            }
            var scale = adapterAlpha.map { $0 / Double(d[0]) } ?? 1
            if let key = alphas[stem] {
                guard let alpha = map.value(key) else { throw EngineError.unsupportedLoRA(file: file, reason: .inconsistent) }
                scale = alpha / Double(d[0])
            }
            let bias = biases[stem]
            if let bias { guard map.shape(bias) == [u[0]], map.reads(bias) else { throw EngineError.unsupportedLoRA(file: file, reason: .inconsistent) } }
            let prefix = (isFlat ? Self.flatPrefixes : Self.prefixes).first(where: stem.hasPrefix) ?? ""
            // Two names of one module: which of them would be applied is the dictionary's order.
            guard modules[String(stem.dropFirst(prefix.count))] == nil else { throw EngineError.unsupportedLoRA(file: file, reason: .inconsistent) }
            modules[String(stem.dropFirst(prefix.count))] = LoRAModule(down: down, up: up, rank: d[0], inn: d[1], out: u[0], scale: scale, bias: bias)
        }
        self.modules = modules
        flat = isFlat
    }

    /// The file at `path`, or what it is refused with: by the import, and by the list of those that no longer read.
    static func opened(_ path: String) throws(EngineError) -> LoRAFile {
        do { return try LoRAFile(path) } catch let e as EngineError { throw e } catch {
            throw EngineError.importRefused(file: (path as NSString).lastPathComponent, detail: "\(error)")
        }
    }

    /// The file's module for the DiT's `name` (dotted), whichever way the file writes it.
    package func module(_ name: String) -> LoRAModule? {
        modules[flat ? name.replacingOccurrences(of: ".", with: "_") : name]
    }

    /// **The modules of the file a family does not reach**, given every module its DiT adapts with its shape: unknown
    /// names, known ones of another shape, a difference of bias on a product that has none. Empty: the family's DiT applies the whole file.
    package func unapplied(by family: [String: LoRAStack.Shape]) -> [String] {
        var reached = Set<String>()
        for (name, shape) in family {
            let key = flat ? name.replacingOccurrences(of: ".", with: "_") : name
            if let m = modules[key], m.out == shape.out, m.inn == shape.inn, m.bias == nil || shape.bias { reached.insert(key) }
        }
        return modules.keys.filter { !reached.contains($0) }.sorted()
    }

    /// **The family whose DiT applies the whole file**: recognized by its tensors (names and shapes), not by what
    /// its metadata claims. `nil` when none does, or — never seen — when several do.
    ///
    /// **Where DiTs share their modules** (MiniMax-H3's image, video and reference DiTs, one block), the file's word
    /// decides among them (`FamilyTraits.loraBases`): three files hold the same tensors, `minimax_h3_image`,
    /// `minimax_h3` and `minimax_h3_ref2va` — the last a DiT the app does not have, its file refused rather than applied
    /// to one that has its shapes. A file naming no base is one such family's only where no other has its modules. A base
    /// named by its file (`baseFile`) is a family's by how that file's name begins (`FamilyTraits.loraBaseFiles`): the
    /// repository beside it holds several DiTs, and what follows is the file's format.
    /// `chosen`: the model the user has in front of them, which settles between those the file leaves possible.
    package func family(chosen: Family? = nil) -> Family? {
        let possible = possible
        return possible.count == 1 ? possible[0] : chosen.flatMap { possible.contains($0) ? $0 : nil }
    }

    /// The families the file may be of: those that have its modules, less those the base it names is not.
    package var possible: [Family] {
        fitting.filter { f in
            if f.traits.loraBases.isEmpty { return true }
            if let base { return f.traits.loraBases.contains(base) }
            if let baseFile { return f.traits.loraBaseFiles.contains(where: baseFile.hasPrefix) }
            return true
        }
    }

    /// The families whose DiT has every module of the file, at its shape: its tensors' word alone.
    var fitting: [Family] { Family.allCases.filter { unapplied(by: LoRAStack.modules(of: $0)).isEmpty } }

    /// **The base the file names**, in its normal form (lowercase letters and digits): kohya's and ai-toolkit's
    /// `ss_base_model_version`, else the model spec's `modelspec.architecture` before `/lora`. `nil` when it names none.
    package var base: String? {
        Self.normal(metadata["ss_base_model_version"] ?? metadata["modelspec.architecture"].map { $0.replacingOccurrences(of: "/lora", with: "") })
    }

    /// **The base's own file, where the LoRA's file names it** (`base_model`, `<repository> <file>.safetensors`: the LoRAs
    /// drbaph converts for ComfyUI), its name in the normal form without its extension. `nil` when no file is named: a
    /// repository alone does not tell which of its DiTs.
    package var baseFile: String? {
        let named = metadata["base_model"]?.split(whereSeparator: { $0 == " " || $0 == "/" }).last { $0.lowercased().hasSuffix(".safetensors") }
        return Self.normal(named.map { String($0.dropLast(".safetensors".count)) })
    }

    private static func normal(_ said: String?) -> String? {
        let normal = said.map { String($0.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) && $0.isASCII }.map(Character.init)) }
        return normal?.isEmpty == false ? normal : nil
    }

    package var ranks: (largest: Int, smallest: Int) {
        let r = modules.values.map(\.rank)
        return (r.max() ?? 0, r.min() ?? 0)
    }
}

/// **A request's LoRAs as a DiT reads them**: each file with its strength, in the stack's order.
package struct LoRAStack {
    /// A module's product `[out, in]`, and where its change lands: the rows `row ..< row + out` of the file's weight
    /// `product` (its key without `.weight`), the module's own name when `nil`.
    package struct Shape: Sendable, Equatable {
        package let out, inn: Int
        package let product: String?
        package let row: Int
        /// Whether the product adds a bias of the module's own width (`<product>.bias`).
        package let bias: Bool
        package init(out: Int, inn: Int, product: String? = nil, row: Int = 0, bias: Bool = false) {
            (self.out, self.inn, self.product, self.row, self.bias) = (out, inn, product, row, bias)
        }
    }

    package let entries: [(file: LoRAFile, strength: Double)]

    package static var none: LoRAStack { LoRAStack(entries: []) }

    package init(entries: [(file: LoRAFile, strength: Double)]) {
        self.entries = entries
    }

    /// The stack of a request, its files opened. A strength of 0 adapts nothing and is left out.
    package init(_ loras: [LoRAEntry]) throws {
        self.init(entries: try loras.filter { $0.strength != 0 }.map { (try LoRAFile($0.path), $0.strength) })
    }

    /// **The stack of a request on `family`'s DiT, each file recognized before any computation**: a file whose every
    /// module the family's DiT adapts. Another family's file is refused by that family's name, an unknown one by its own.
    package init(_ loras: [LoRAEntry], on family: Family) throws {
        try self.init(loras)
        let modules = Self.modules(of: family)
        for entry in entries where !entry.file.possible.contains(family) {
            let name = (entry.file.path as NSString).lastPathComponent
            if let other = entry.file.family() {
                throw EngineError.loraForOtherModel(lora: name, target: other.rawValue, model: family.rawValue)
            }
            let fits = entry.file.unapplied(by: modules).isEmpty
            throw EngineError.unsupportedLoRA(file: name, reason: fits || !entry.file.fitting.isEmpty ? .unknownBase : .noTarget)
        }
    }

    /// A family's adaptable modules (`FamilyTraits.loraModules`), asked once a process. Its graphs are the app's own: one
    /// that does not read is a broken build, not a file to refuse.
    package static func modules(of family: Family) -> [String: Shape] {
        cache.withLock { known in
            if let m = known[family] { return m }
            let m: [String: Shape]
            do { m = try family.traits.loraModules() } catch { fatalError("\(family.rawValue)'s LoRA modules: \(error)") }
            known[family] = m
            return m
        }
    }
    private static let cache = OSAllocatedUnfairLock<[Family: [String: Shape]]>(initialState: [:])

    package var isEmpty: Bool { entries.isEmpty }

    /// **`file`, the DiT's, under the stack's differences of bias**: each summed into its product's bias as it is read
    /// (`SafeTensors.adding`), times its file's strength. `file` itself where the stack has none; else its every product's
    /// bias is named, changed or not, so that a list's blocks stay laid alike.
    package func biased(_ file: SafeTensors, on family: Family) throws -> SafeTensors {
        guard entries.contains(where: { $0.file.modules.values.contains { $0.bias != nil } }) else { return file }
        var additions: [String: [SafeTensors.Addition]] = [:]
        for (name, shape) in Self.modules(of: family).sorted(by: { $0.key < $1.key }) where shape.bias {
            let key = (shape.product ?? name) + ".bias"
            let changes = entries.compactMap { entry -> SafeTensors.Addition? in
                guard let m = entry.file.module(name), let bias = m.bias, m.out == shape.out, m.inn == shape.inn else { return nil }
                return entry.file.map.addition(bias, scale: Float(entry.strength))
            }
            // A change to a bias the file does not hold is refused by the engine, never left out.
            guard !changes.isEmpty || file.tensors[key] != nil else { continue }
            additions[key, default: []] += changes
        }
        return try file.adding(additions)
    }
}

// MARK: - The low-rank path in a family's functions

/// **A product a LoRA may adapt, as a family's function reads it**: the function's argument (`name`: its factors are
/// `<name>_down` and `<name>_up`), the weight of the DiT's file it reads (`key`, without `.weight`), its shape.
package struct LoRAProduct: Sendable, Equatable {
    package let name, key: String
    package let inn, out: Int
    package init(name: String, key: String, inn: Int, out: Int) { (self.name, self.key, self.inn, self.out) = (name, key, inn, out) }
    init(_ p: GraphBlock.Adapted) { self.init(name: p.name, key: p.key, inn: p.inn, out: p.out) }
}

extension LoRAStack {
    /// A module of a file of the stack landing on a product: its factors, its first row there, and its scale with the
    /// file's strength (`strength · alpha / rank`).
    struct Landing {
        let file: LoRAFile
        let module: LoRAModule
        let row: Int
        let scale: Double
    }

    /// **What lands on the product `key` of `family`'s DiT**, in the stack's order: every module whose shape is the one
    /// the family adapts (a file was recognized whole before, `init(_:on:)`).
    func landings(on key: String, modules: [String: Shape]) -> [Landing] {
        let targets = modules.filter { ($0.value.product ?? $0.key) == key }.sorted { $0.key < $1.key }
        return entries.flatMap { entry in
            targets.compactMap { name, shape -> Landing? in
                guard let m = entry.file.module(name), m.out == shape.out, m.inn == shape.inn else { return nil }
                return Landing(file: entry.file, module: m, row: shape.row, scale: entry.strength * m.scale)
            }
        }
    }

    /// **The bands of `p` its landings lie on**: modules all of one width under the product's, each on a band of that
    /// width (a fused `qkv` adapted by its thirds), the product's width over theirs; 1 otherwise — a module on the whole
    /// product, or of mixed widths: the dense path.
    func bands(_ p: LoRAProduct, _ landings: [Landing]) -> Int {
        let widths = Set(landings.map(\.module.out))
        guard widths.count == 1, let n = widths.first, n < p.out, p.out % n == 0, landings.allSatisfy({ $0.row % n == 0 }) else { return 1 }
        return p.out / n
    }

    /// The ranks landing on each of `bands` bands of `p`.
    func bandRanks(_ p: LoRAProduct, _ landings: [Landing], bands: Int) -> [Int] {
        landings.reduce(into: [Int](repeating: 0, count: bands)) { r, l in r[bands == 1 ? 0 : l.row / (p.out / bands)] += l.module.rank }
    }

    /// **The layout a function is written at for the products `same`** (one argument, every layer that calls it): their
    /// bands where every one adapted lies on the same, else 1; a band's rank the largest sum landing on one, padded
    /// (`LowRank.padded`). Nil when none is adapted.
    func layout(of same: [LoRAProduct], modules: [String: Shape]) -> LowRank.Layout? {
        let adapted = same.map { ($0, landings(on: $0.key, modules: modules)) }.filter { !$0.1.isEmpty }
        guard !adapted.isEmpty else { return nil }
        let each = Set(adapted.map { bands($0.0, $0.1) }), b = each.count == 1 ? each.first! : 1
        let rank = adapted.map { bandRanks($0.0, $0.1, bands: b).max()! }.max()!
        return LowRank.Layout(rank: b * LowRank.padded(rank), bands: b)
    }

    /// **The layouts a DiT's functions are written at**, by argument: each name of `products` (a block's, every block's;
    /// an edge's, its own) at the layout over every product of that name (`layout(of:modules:)`); none where nothing lands.
    package func ranks(_ products: [LoRAProduct], on family: Family) -> [String: LowRank.Layout] {
        guard !isEmpty else { return [:] }
        let modules = Self.modules(of: family)
        return Dictionary(grouping: products, by: \.name).compactMapValues { layout(of: $0, modules: modules) }
    }

    /// **The factors of `products` written into their tensors** (`<prefix><product>_down` and `_up`, of `LowRank.bytes`;
    /// theirs by `pointer`, the stage's): each module landing on a product side by side along its band's rank, its up rows
    /// at its own rows of the band, times its scale — a product nothing lands on, zeros. Before the first call.
    package func write(_ products: [LoRAProduct], on family: Family, ranks: [String: LowRank.Layout], element: NDArray.ScalarType,
                       prefix: String = "", into pointer: (String) -> UnsafeMutableRawPointer) throws {
        try write(products, modules: Self.modules(of: family), ranks: ranks, element: element, prefix: prefix, into: pointer)
    }

    /// **The ranks of a DiT drawn from its graph** (`GraphBlock.adapted`): every product it reads, a rank where one of the
    /// family's modules lands (`modules`), none elsewhere. Products one function reads on two ranges of rows
    /// (`GraphBlock.Adapted.read`), one layout: where a LoRA adapts one of them alone, the other's factors are zeros.
    package func ranks(_ drawn: GraphBlock, on family: Family) throws -> [String: LowRank.Layout] {
        guard !isEmpty else { return [:] }
        let products = try drawn.adapted().flatMap(\.products)
        let read = ranks(products.map { LoRAProduct(name: $0.read, key: $0.key, inn: $0.inn, out: $0.out) }, on: family)
        return Dictionary(products.compactMap { p in read[p.read].map { (p.name, $0) } }) { a, _ in a }
    }

    /// **Its factors written** (`write`), each group's under its prefix, the edges' under none; `group`: the one group a
    /// declaration of a group alone holds (its edges none).
    package func write(_ drawn: GraphBlock, on family: Family, ranks: [String: LowRank.Layout], element: NDArray.ScalarType, group: String? = nil,
                       into pointer: (String) -> UnsafeMutableRawPointer) throws {
        guard !ranks.isEmpty else { return }
        for g in try drawn.adapted() where group.map({ g.prefix == $0 + "." }) ?? true {
            try write(g.products.map(LoRAProduct.init), on: family, ranks: ranks, element: element, prefix: g.prefix, into: pointer)
        }
    }

    func write(_ products: [LoRAProduct], modules: [String: Shape], ranks: [String: LowRank.Layout], element: NDArray.ScalarType,
               prefix: String = "", into pointer: (String) -> UnsafeMutableRawPointer) throws {
        for p in products {
            guard let layout = ranks[p.name] else { continue }
            let landings = landings(on: p.key, modules: modules)
            let (R, bands) = (layout.rank, layout.bands), place = R / bands, n = p.out / bands
            let laid = bandRanks(p, landings, bands: bands)
            guard bands == 1 || self.bands(p, landings) == bands || landings.isEmpty, let most = laid.max(), most <= place else {
                throw ProgramError("\(p.key): the LoRAs add a rank of \(laid.max() ?? 0) to a place of \(place)")
            }
            // down [R, in] and up [n, R], as a file stores its factors: band b's modules side by side in its columns
            // b · R/B ..< (b + 1) · R/B, each module's up rows at its own rows of the band.
            var down = [Float](repeating: 0, count: R * p.inn), up = [Float](repeating: 0, count: n * R)
            var used = [Int](repeating: 0, count: bands)
            for l in landings {
                let m = l.module
                guard let d = l.file.map.floats(m.down), let u = l.file.map.floats(m.up), l.row + m.out <= p.out, m.inn == p.inn else {
                    throw EngineError.unsupportedLoRA(file: (l.file.path as NSString).lastPathComponent, reason: .inconsistent)
                }
                let band = bands == 1 ? 0 : l.row / n, row = l.row - band * n, column = band * place + used[band]
                for j in 0..<m.rank { for k in 0..<p.inn { down[(column + j) * p.inn + k] = d[j * m.inn + k] } }
                let s = Float(l.scale)
                for i in 0..<m.out { for j in 0..<m.rank { up[(row + i) * R + column + j] = s * u[i * m.rank + j] } }
                used[band] += m.rank
            }
            try down.withUnsafeBufferPointer { d in
                try up.withUnsafeBufferPointer { u in
                    try LowRank.write(down: d.baseAddress!, up: u.baseAddress!, rank: R, inn: p.inn, out: n,
                                      into: pointer(prefix + p.name + "_down"), pointer(prefix + p.name + "_up"), rank: R,
                                      element: element)
                }
            }
        }
    }
}

// MARK: - The library's LoRAs

extension Library {
    /// Where the library keeps a family's LoRAs: `store/loras/<family>/`, each the file its publisher wrote.
    package func loraFolder(_ family: Family) -> String { map("loras/\(family.rawValue)") }

    private static let cards = ReadOnce<Result<LoRACard, EngineError>>()

    /// **The LoRAs the library holds**, read in their files — `for`: only those targeting this model. A file that no
    /// longer reads is left out (`unreadableLoRAs`).
    package func loras(for model: String? = nil) -> [LoRACard] {
        LoRACard.filter(readLoRAs().compactMap { try? $0.read.get() }, for: model)
    }

    /// **The files of the LoRA folders that no longer read**, each with what an import of it would be refused with: a
    /// version of the app may have taken what this one refuses, and only a list that shows it lets it be removed.
    package func unreadableLoRAs() -> [UnreadableLoRA] {
        readLoRAs().compactMap { file in
            guard case .failure(let reason) = file.read else { return nil }
            // The card a removal takes: nothing of it was read but its name and its folder.
            let card = LoRACard(path: file.path, rawName: LoRACard.rawName(path: file.path), target: file.family.rawValue,
                                rank: 0, smallestRank: 0)
            return UnreadableLoRA(card: card, reason: reason, bytes: Self.fileSize(file.path) ?? 0)
        }
    }

    private func readLoRAs() -> [(path: String, family: Family, read: Result<LoRACard, EngineError>)] {
        Family.allCases.flatMap { family in
            let folder = loraFolder(family)
            let names = (try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []
            return names.filter(WeightsFile.isWeights).sorted().map { name in
                let path = (folder as NSString).appendingPathComponent(name)
                let read = Self.cards.value(path) {
                    Result { () throws(EngineError) in LoRACard(file: try LoRAFile.opened(path), family: family) }
                }
                return (path, family, read)
            }
        }
    }

    /// **Imports a LoRA: recognized, then copied as it is** into its family's folder — nothing is converted, the
    /// render reads the publisher's file. Refused by name when it is not a LoRA, or when no family's DiT applies
    /// every module it adapts (the closest family's missing modules said). Another file of the same name stays: the newcomer's is told
    /// apart (`ModelImport.place`).
    package func importLoRA(_ file: String, chosen: Family? = nil, cancellation: Cancellation? = nil) throws(EngineError) -> LoRACard {
        try EngineError.boundary {
            let name = (file as NSString).lastPathComponent
            guard FileManager.default.fileExists(atPath: file) else { throw EngineError.fileMissing(path: file) }
            let lora = try LoRAFile.opened(file)
            guard let family = lora.family(chosen: chosen) else { throw lora.refused() }
            let folder = loraFolder(family), place = ModelImport.place((name as NSString).deletingPathExtension, of: file, in: folder)
            try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
            if !place.held { try ModelImport.copyIn(file, to: place.path, cancellation: cancellation) }
            return LoRACard(file: try LoRAFile(place.path), family: family)
        }
    }

    /// Removes a LoRA of the library: its file.
    package func removeLoRA(_ card: LoRACard) throws {
        guard Family.allCases.contains(where: { card.path.hasPrefix(loraFolder($0) + "/") }) else {
            throw EngineError.fileMissing(path: card.path)
        }
        try FileManager.default.removeItem(atPath: card.path)
    }
}

extension Engine.Render.LoRAOrigin {
    /// **What a render's LoRA is known by outside the app**: its file's name without the extension, and the sha256 of
    /// the file — the publisher's bytes, copied as they are at the import (`ModelImport.copyIn`), which Civitai keeps
    /// for every file it scanned. Hashed once while the file keeps its size, date and inode (`ModelImport.Hashes`);
    /// `nil` when it does not read.
    package init(_ entry: LoRAEntry) async {
        self.init(entry, sha256: try? await ModelImport.Hashes.shared.sha256(entry.path))
    }

    /// Its name, and `sha256` as its file's digest.
    package init(_ entry: LoRAEntry, sha256: String?) {
        self.init(name: ((entry.path as NSString).lastPathComponent as NSString).deletingPathExtension, sha256: sha256)
    }
}

extension LoRACard {
    /// The card of a recognized file: its ranks, and what its trainer wrote of it.
    package init(file: LoRAFile, family: Family) {
        let said = file.metadata
        let raw = LoRACard.rawName(path: file.path)
        let trainer = said["ss_output_name"].flatMap { $0.isEmpty || $0 == raw ? nil : $0 }
        self.init(path: file.path, rawName: raw, target: family.rawValue, rank: file.ranks.largest, smallestRank: file.ranks.smallest,
                  resolution: said["modelspec.resolution"], trainedOn: said["ss_sd_model_name"], trainerName: trainer,
                  triggers: LoRAFile.triggers(said))
    }
}
