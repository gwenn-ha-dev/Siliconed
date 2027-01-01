import Foundation
import Measurement
import SiliCore
import SiliconedKit

// **One check's arguments, the same grammar for every stage**:
//
//     silicheck <model> <stage> [--size 512|1024|WxH] [--edit N] [--goldens DIR] [--map PATH]
//                                     [--neural-engine off|on|ROWS] [--format file|f16]
//
// `--neural-engine` is the user's switch (`CoreAI.neuralEngine`), and it gives the ANE's share alone: a control is
// judged on the GPU alone unless it says otherwise — `on`, the engine gives the Neural Engine the rows it chooses; a
// count, as many rows as it says (0: the GPU alone). The stage prints what it gave. The switch never picks the format:
// the ratio f16 / the file's format this Mac measured does, or `--format` (`CoreAI.format`), a control's word on it —
// the file's, or f16 under the guard.
//
// Without `--size`, a stage is checked at its first size (`Stage.sizes`), the one its model renders.
//
// Named options only, no positional magic: `--size` is the only thing that names a size, so a number
// meant for something else is never taken for one. An option a stage does not accept is a usage
// error, not silently ignored.

/// The parsed options of one `check <model> <stage>` run.
package struct Invocation: Sendable {
    /// The size the golden tensors were written at, as their file names spell it: `512`, `768x512`.
    package let size: String
    package let width: Int
    package let height: Int
    /// `--edit N`: the number of reference images (Qwen-Image-2.1's editing).
    package let edit: Int?
    /// `--map PATH`: another DiT file than the stack's installed one.
    package let map: String?
    package let goldens: Goldens
    /// A stage's own options (`--sequence 256`), by name, the last value given.
    package let extras: [String: String]
    /// The same, every value given, in order: a repeated option (`--reference a --reference b`).
    package let repeated: [String: [String]]

    /// The options every stage accepts.
    package static let common: Set<String> = ["--size", "--goldens", "--neural-engine", "--format"]

    /// Parses `arguments` (what follows `check <model> <stage>`), refusing any option outside `accepted`
    /// and `common`. `defaultSize`: the stage's own, when `--size` is absent.
    package init(_ arguments: [String], accepted: Set<String>, defaultSize: String) throws {
        let all = accepted.union(Self.common)
        let scanned: Flags
        switch Flags.scan(arguments, valued: all, switches: []) {
        case .success(let f): scanned = f
        case .failure(.unknownFlag(let option)):
            throw UsageError("this stage does not take \(option) (it takes: \(all.sorted().joined(separator: " ")))")
        case .failure(.flagWithoutValue(let option)): throw UsageError("\(option) expects a value")
        }
        if let word = scanned.allWords.first { throw UsageError("unexpected argument '\(word)': options are named (--size 1024)") }
        let values = scanned.values
        let size = values["--size"]?.last ?? defaultSize
        guard let (w, h) = Format.parse(size), w >= Format.minimumSide, h >= Format.minimumSide else {
            throw UsageError("--size \(size): 512, 1024 or WxH (768x512)")
        }
        self.size = Format.fileLabel(width: w, height: h)
        (width, height) = (w, h)
        edit = try values["--edit"]?.last.map {
            guard let n = Int($0), n >= 1 else { throw UsageError("--edit \($0): a count of reference images, 1 or more") }
            return n
        }
        map = values["--map"]?.last
        // The process's switch, and a control's own share of the Neural Engine: every plan the stage makes reads them.
        if let word = values["--neural-engine"]?.last {
            switch word {
            case "off": (CoreAI.neuralEngine, CoreAI.neuralEngineRows) = (false, nil)
            case "on": (CoreAI.neuralEngine, CoreAI.neuralEngineRows) = (true, nil)
            default:
                guard let n = Int(word), n >= 0 else { throw UsageError("--neural-engine \(word): off, on or a count of rows") }
                (CoreAI.neuralEngine, CoreAI.neuralEngineRows) = (true, n)
            }
        }
        if let word = values["--format"]?.last {
            guard let format = Block.Format(rawValue: word) else { throw UsageError("--format \(word): file or f16") }
            CoreAI.format = format
        }
        goldens = Goldens(directory: values["--goldens"]?.last)
        extras = values.compactMapValues(\.last).filter { !Self.known.contains($0.key) }
        repeated = values.filter { !Self.known.contains($0.key) }
    }

    /// The options parsed above; any other accepted option lands in `extras`.
    private static let known: Set<String> = ["--size", "--goldens", "--edit", "--map", "--neural-engine", "--format"]

    /// **The DiT of `family` judged**: `--map`, else the stack's installed one; missing, or of other weights than the
    /// stack's goldens were made for (`MapCheck`), the stage is skipped. A file of neither stack is judged where `--map` and
    /// `--goldens` both name it and its own references, `--stack` saying whose rule applies.
    package func ditMap(of family: Family, int8: Bool) throws -> String {
        let path = try map ?? Library.processWide.map(family.judged(.dit, in: int8 ? .int8 : .float))
        guard FileManager.default.fileExists(atPath: path) else { throw Skip("map missing: \(path) — installed by the app") }
        return try MapCheck.use(path, golden: int8 ? .int8 : .float, own: map != nil && goldens.named)
    }

    /// **The int8 stack is judged**, on its goldens: `--stack int8`; without `--stack`, the format read in the file given
    /// (`--map`) says it, and with neither the float stack is. Any other stack is a usage error.
    package func int8() throws -> Bool {
        switch extras["--stack"] {
        case nil: return map.flatMap { WeightFormat.read(at: $0) }?.stack == .int8
        case "float": return false
        case "int8": return true
        case let other?: throw UsageError("--stack \(other): int8 (or float, the default)")
        }
    }

    /// A stage's own integer option, `fallback` when absent.
    package func integer(_ option: String, _ fallback: Int) throws -> Int {
        guard let text = extras[option] else { return fallback }
        guard let value = Int(text) else { throw UsageError("\(option) \(text): an integer") }
        return value
    }
}

/// **Where the golden tensors are.** `--goldens DIR`, else `SILICONED_GOLDENS`, else `goldens/` in the
/// current directory. They are not shipped: the reference's licenses do not allow it, and they weigh
/// gigabytes. The oracle scripts write them (`silicheck list` names the script of each stage).
package struct Goldens: Sendable {
    package let directory: String
    /// The directory was named by `--goldens`, not taken by default.
    package let named: Bool
    /// Every golden opened, kept mapped as long as the invocation lives: a stage reads them through
    /// pointers (`float32`), and a release build may free a file right after its last named use.
    private let opened = Opened()

    private final class Opened: @unchecked Sendable {
        private let lock = NSLock()
        private var files: [SafeTensors] = []
        func keep(_ file: SafeTensors) -> SafeTensors { lock.withLock { files.append(file) }; return file }
    }

    /// The file opened and mapped at once: a mapping the system refuses is an error of the file, not a tensor missing.
    private func kept(_ path: String) throws -> SafeTensors {
        let file = try SafeTensors(path)
        if let any = file.tensors.first(where: { $0.value.stored == .asListed })?.key { _ = try file.mapped(any) }
        return opened.keep(file)
    }

    package init(directory: String?) {
        named = directory != nil
        self.directory = directory ?? ProcessInfo.processInfo.environment["SILICONED_GOLDENS"] ?? "goldens"
    }

    package func path(_ file: String) -> String { (directory as NSString).appendingPathComponent(file) }

    package func exists(_ file: String) -> Bool { FileManager.default.fileExists(atPath: path(file)) }

    /// A golden the stage cannot run without: missing, the check is skipped and says which.
    package func open(_ file: String) throws -> SafeTensors {
        let p = path(file)
        guard FileManager.default.fileExists(atPath: p) else {
            throw Skip("golden missing: \(p) — written by the stage's oracle script (`silicheck list`)")
        }
        return try kept(p)
    }

    /// An input file of the reference's (a test image), in `inputs/` beside the goldens.
    package func input(_ name: String) throws -> URL {
        let p = path("inputs/" + name)
        guard FileManager.default.fileExists(atPath: p) else { throw Skip("input missing: \(p)") }
        return URL(fileURLWithPath: p)
    }

    /// A golden's manifest, the `.json` the oracle writes beside it.
    package func manifest(_ stem: String) throws -> [String: Any] {
        let p = path(stem + ".json")
        guard FileManager.default.fileExists(atPath: p) else { throw Skip("manifest missing: \(p)") }
        return try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: p))) as? [String: Any] ?? [:]
    }

    /// **The reference run in bf16**, which a bf16 path is judged beside (`Judge`'s `half`): missing, the stage is
    /// skipped with the script that writes it — never judged against an f32 floor the path does not claim.
    package func half(_ file: String, script: String) throws -> SafeTensors {
        guard exists(file) else { throw Skip("bf16 reference missing: \(path(file)) — \(script)") }
        return try kept(path(file))
    }

    /// **The reference run with the publisher's int8 products** (ComfyUI's `int8_linear`: the activation rotated,
    /// cast into int8 with a scale a row, int8 × int8 exact, the rest in bf16), which an int8 stack's DiT is judged beside
    /// in place of the bf16 one: its publisher's own arithmetic on the same codes, which the engine's W8A8 is held to.
    /// Missing, the stage is skipped.
    package func int8(_ file: String, script: String) throws -> SafeTensors {
        guard exists(file) else { throw Skip("W8A8 reference missing: \(path(file)) — \(script)") }
        return try kept(path(file))
    }

    /// A golden the stage reads when present (a witness, a bf16 reference).
    package func optional(_ file: String) -> SafeTensors? {
        exists(file) ? try? kept(path(file)) : nil
    }
}

extension SafeTensors {
    /// The integers of a golden, without conversion. `input_ids` and `attention_mask` are published as `I32`:
    /// materializing them as fp32 would work — 151,643 fits exactly in a `Float` — but comparing tokens through floats is
    /// an invitation not to see a one-bit error on a vocabulary identifier.
    func int32(_ name: String) -> UnsafeBufferPointer<Int32>? {
        guard let t = tensors[name], t.dtype == "I32" || t.dtype == "U32" else { return nil }
        return (try? mapped(name))?.bindMemory(to: Int32.self)
    }

    /// An fp32 view, without a copy. Nil if the file does not store F32: nothing is converted silently — an oracle that
    /// changes type along the way is no longer an oracle.
    func float32(_ name: String) -> UnsafeBufferPointer<Float>? {
        guard let t = tensors[name], t.dtype == "F32" else { return nil }
        return (try? mapped(name))?.bindMemory(to: Float.self)
    }
}

/// **What a family's checks judge is its first model**, whose DiT the references were written for.
extension Family {
    /// The stacks of the model judged.
    var stacks: [Stack] { ModelCard.of(self).stacks }

    /// The place of `component` in the stack a check judges; skipped where the family publishes none.
    func judged(_ component: Component, in stack: Stack) throws -> String {
        guard let place = ModelCard.of(self).places(stack)[component] else { throw Skip("\(rawValue): no \(component.rawValue) in a \(stack.rawValue) stack") }
        return place
    }

    /// The model a check judges: the stack's files, its DiT at `dit` (`Invocation.ditMap`).
    func judged(_ stack: Stack, dit: String) throws -> Model {
        try traits.model(Library.processWide, traits.card, ModelCard.of(self).places(stack).merging([.dit: dit]) { _, given in given })
    }
}
