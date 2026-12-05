import CoreAI
import Foundation
import Measurement
import Metal
import SiliCore

// **What every family shares**: a map's tensors by name and shape, whether the user lets a render take the Neural
// Engine, the bridge from `async` work to the render queue.
//
// **A publisher's int8 safetensors is read as it is published** (ComfyUI's convention, the same at Comfy-Org and
// Bedovyy): `<module>.weight` I8 `[out, in]`, its scales a row in `<module>.weight_scale` F32 `[out, 1]`, and what
// they mean in `<module>.comfy_quant`, a JSON text stored as bytes — `{"format": "int8_tensorwise", "convrot": true,
// "convrot_groupsize": 256}`. ComfyUI's « fp8 scaled » is read too, in bf16: `<module>.weight` F8_E4M3, its one scale
// in `<module>.weight_scale`, `{"format": "float8_e4m3fn"}` (the engine's `SafeTensors` widens it). Any other format is
// refused: codes read as another quantization give a plausible, wrong weight.

/// **A map's tensors, by the names a family gives them**: a safetensors, or the shards behind an index. Names and shapes
/// only — what an import is recognized by (`ModelImport`, `LoRAFile`); the values are the engine's to read.
package final class MapWeights {
    package let path: String
    /// Each file of the map, and the file each key lies in.
    private let files: [Safetensors]
    private let place: [String: Int]

    /// What a DiT's tensors may lie under: nothing in most publishers' files, a checkpoint's prefix in ComfyUI's,
    /// `net.` in Cosmos-Predict2's own files (Anima's base and what is trained from it).
    package static let checkpointPrefixes = ["model.diffusion_model.", "diffusion_model.", "net."]

    /// **The prefix `file` keeps a DiT's tensors under**: "" when none, else the first of `checkpointPrefixes` under which
    /// `marker`, a key of that DiT alone, lies; nil when it lies under none.
    package static func checkpointPrefix(of file: SafeTensors, marker: String) -> String? {
        ([""] + checkpointPrefixes).first { file.tensors[$0 + marker] != nil }
    }

    /// **A DiT's file read under its prefix** (`checkpointPrefix`, `SafeTensors(_:under:)`): its tensors by the names the
    /// family gives them, whether a publisher's file or a whole checkpoint keeps them. `marker` under no prefix: not the
    /// family's DiT.
    package static func dit(_ path: String, marker: String) throws -> SafeTensors {
        guard let prefix = checkpointPrefix(of: try SafeTensors(path), marker: marker) else { throw EngineError.corruptMap(file: path) }
        return try SafeTensors(path, under: prefix)
    }

    /// **A DiT's depth, its file's**: its numbered stack `stack.0`, `stack.1`… read up to the first
    /// block without `tensor`. A fine-tune may be deeper than its family's published model — Fn-Moment Anima V5 has 40
    /// blocks where Anima has 28 —: its blocks are the same functions at the same width, only their count is its own.
    package static func depth(_ file: SafeTensors, stack: String, tensor: String) -> Int {
        var n = 0
        while file.tensors["\(stack).\(n).\(tensor)"] != nil { n += 1 }
        return n
    }
    /// The prefixes a key is also looked up under, or without (none: the file is read as it is).
    private let prefixes: [String]

    /// **A DiT's file**: each tensor found by the name the family gives it, whether the file keeps it under that name,
    /// under a checkpoint's prefix, or without the prefix the publisher's own file carries.
    package convenience init(dit path: String) throws { try self.init(path, under: Self.checkpointPrefixes) }

    package init(_ path: String, under prefixes: [String] = []) throws {
        self.path = path
        self.prefixes = prefixes
        let paths = Self.files(path).filter { !$0.hasSuffix(".index.json") }
        if path.hasSuffix(".index.json"), paths.isEmpty { throw ProgramError("\(path): an index that names no shard") }
        files = try paths.map { try Safetensors(path: $0) }
        var place: [String: Int] = [:]
        for (i, file) in files.enumerated() { for key in file.entries.keys { place[key] = i } }
        self.place = place
        for key in keys where key.hasSuffix(".comfy_quant") {
            guard let text = entry(key), text.entry.dtype == "U8", let pointer = files[text.file].pointer(text.entry.name),
                  let said = try? JSONSerialization.jsonObject(with: Data(bytes: pointer, count: text.entry.bytes)) as? [String: Any],
                  let format = said["format"] as? String, ["int8_tensorwise", "float8_e4m3fn"].contains(format) else {
                throw ProgramError("\(path): \(key) is not an int8 or fp8 quantization this app reads")
            }
            guard said["convrot"] as? Bool == true else { continue }
            guard let group = said["convrot_groupsize"] as? Int, group > 0 else {
                throw ProgramError("\(path): \(key) rotates without a group size")
            }
        }
    }

    /// **The files a map is made of**: itself, and behind a shards' index (`….index.json`) each shard it names, beside
    /// it. What weighs, moves or is checked as one map.
    package static func files(_ path: String) -> [String] {
        guard path.hasSuffix(".index.json"), let data = FileManager.default.contents(atPath: path),
              let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String] else {
            return [path]
        }
        let folder = (path as NSString).deletingLastPathComponent
        return [path] + Set(map.values).sorted().map { (folder as NSString).appendingPathComponent($0) }
    }

    package var keys: [String] { Array(place.keys) }
    /// The file's own key for `key`: itself, else without the prefix it carries, else under one.
    private func fileKey(_ key: String) -> String {
        if prefixes.isEmpty || place[key] != nil { return key }
        let bare = prefixes.first(where: key.hasPrefix).map { String(key.dropFirst($0.count)) } ?? key
        return ([bare] + prefixes.map { $0 + bare }).first { place[$0] != nil } ?? key
    }
    private func entry(_ key: String) -> (file: Int, entry: Safetensors.Entry)? {
        let k = fileKey(key)
        guard let i = place[k], let e = files[i].entries[k] else { return nil }
        return (i, e)
    }
    package func has(_ key: String) -> Bool { entry(key) != nil }
    package func shape(_ key: String) -> [Int]? { entry(key)?.entry.shape }

    /// **A tensor's values in f32**, from f32, bf16 or f16 (exact): a LoRA's factors, as its trainer stored them. `nil`
    /// for another element.
    package func floats(_ key: String) -> [Float]? {
        guard let (i, e) = entry(key), let p = files[i].pointer(e.name) else { return nil }
        switch e.dtype {
        case "F32": return (0..<e.count).map { p.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
        case "F16": return (0..<e.count).map { Float(Float16(bitPattern: p.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self))) }
        case "BF16": return (0..<e.count).map { Float(bitPattern: UInt32(p.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) << 16) }
        default: return nil
        }
    }

    /// A scalar's value, whatever float it is stored in (a LoRA's `alpha`: f32, bf16 or f16 by the trainer).
    package func value(_ key: String) -> Double? {
        guard let (i, e) = entry(key), e.count == 1, let p = files[i].pointer(e.name) else { return nil }
        switch e.dtype {
        case "F64": return p.loadUnaligned(as: Double.self)
        case "F32": return Double(p.loadUnaligned(as: Float.self))
        case "F16": return Double(Float16(bitPattern: p.loadUnaligned(as: UInt16.self)))
        case "BF16": return Double(Float(bitPattern: UInt32(p.loadUnaligned(as: UInt16.self)) << 16))
        default: return nil
        }
    }
}

/// A translation that cannot be written against what it was given (a weight missing from a map, an unknown layout).
package struct ProgramError: Error, CustomStringConvertible {
    package let description: String
    package init(_ description: String) { self.description = description }
}

/// **What a DiT computes in**, the same rule for every family, whose block is written in Flow: the GPU's format the
/// engine fixes for the render — the file's (the Standard's bf16, the Compact's codes int8 × int8 under bf16 activations,
/// no guard) or f16 under the guard (`shared`, the weights `SharedWeights` says) —, and beside the ANE or not
/// (`Block.Share`, the Neural Engine switch), the ANE under the guard on its rows in either (`Block.Declaration.beside`).
package enum Arithmetic: Equatable, Sendable, CustomStringConvertible {
    case file(codes: Bool, Block.Share)
    case shared(SharedWeights, Block.Share)

    /// The ANE's share under the switch: none (the GPU alone); the rows a control says (`CoreAI.neuralEngineRows`);
    /// found in flight.
    static func share(neuralEngine: Bool) -> Block.Share {
        !neuralEngine ? .gpu : CoreAI.neuralEngineRows.map { .told($0) } ?? .inFlight
    }

    /// **What a DiT computes in**: `format`, the one the engine fixes for the render, whatever the switch; the switch gives
    /// the ANE its share in either (in the file's format, beside the GPU: `Block.Declaration.beside`).
    package static func planned(codes: Bool, neuralEngine: Bool, format: Block.Format) -> Arithmetic {
        switch format {
        case .file: return .file(codes: codes, share(neuralEngine: neuralEngine))
        case .f16: return .shared(codes ? .codes : .half, share(neuralEngine: neuralEngine))
        }
    }

    /// **The arithmetic a render of a map takes**: `planned` in the format a control says (`CoreAI.format`), else the one
    /// this Mac's ratio says for its block's form — measured first under `budget` where this Mac has none
    /// (`Block.Format.measured`): a render waits for its format, it never opens in one it would leave at the next.
    static func taken(file: SafeTensors, codes marker: String, budget: Int, _ declaration: (Arithmetic) -> Block.Declaration) async throws -> Arithmetic {
        let (codes, neuralEngine) = (Self.codes(file, marker: marker), CoreAI.neuralEngineInForce)
        if let format = CoreAI.format { return planned(codes: codes, neuralEngine: neuralEngine, format: format) }
        func declared(_ format: Block.Format) -> Block.Declaration { declaration(planned(codes: codes, neuralEngine: neuralEngine, format: format)) }
        let format = try await Block.Format.measured(file: declared(.file), f16: declared(.f16), files: [file], budget: budget)
        return planned(codes: codes, neuralEngine: neuralEngine, format: format)
    }

    /// **A DiT's two formats, to measure** (`Block.Format.Measurement`): its block declared in each, beside the ANE as
    /// the switch says.
    private static func measurement(file: SafeTensors, codes: Bool, neuralEngine: Bool, budget: Int,
                                    _ declaration: (Arithmetic) -> Block.Declaration) -> Block.Format.Measurement {
        func candidate(_ format: Block.Format) -> Block.Format.Measurement.Candidate {
            let a = planned(codes: codes, neuralEngine: neuralEngine, format: format)
            return .init(declaration(a), share: a.share)
        }
        return .init(file: candidate(.file), f16: candidate(.f16), files: [file], budget: budget)
    }

    /// **Whether a DiT's file holds the Compact's codes**: its product `marker` (a key of the file, `.weight` included)
    /// stored I8.
    package static func codes(_ file: SafeTensors, marker: String) -> Bool { file.tensors[marker]?.dtype == "I8" }

    /// **A render's DiT, judged**: its arithmetic (`taken`, its format measured first where this Mac has none), then the block of that
    /// `declaration` judged under `budget` on the floor the process comes back to, `pending` on it (`Block.admit`), nothing
    /// allocated nor read: refused with its figure (`OverBudget`) before any computation of the render. What it judged —
    /// its functions built and named — is what `block` opens. `marker`: the product whose element says the Compact
    /// (`codes`). `pending`: what the render's loop will hold beside it (`RenderLoop.held`).
    package static func admit(file: SafeTensors, codes marker: String, budget: Int, pending: Int = 0,
                              _ declaration: (Arithmetic) -> Block.Declaration) async throws -> Admitted {
        let arithmetic = try await taken(file: file, codes: marker, budget: budget, declaration)
        let block = try Block.admit(declaration(arithmetic), files: [file], budget: budget, share: arithmetic.share,
                                    floor: Stage.restingFloor() + pending)
        return Admitted(block: block, arithmetic: arithmetic)
    }

    /// A DiT judged (`admit`): its block's opening and its arithmetic.
    package struct Admitted: Sendable {
        let block: Block.Admitted
        package let arithmetic: Arithmetic
    }

    /// **A render's DiT, opened** from what `admit` judged, on the share its arithmetic says (`Block.open`): its plan
    /// judged again on the floor now, `pending` on it. The format stays the one `admit` took for the render; only the
    /// ANE's share moves in flight.
    package static func block(_ admitted: Admitted, pending: Int = 0) async throws -> (block: Block, arithmetic: Arithmetic) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        return (try await Block.open(device, admitted.block, pending: pending), admitted.arithmetic)
    }

    /// **What `block` would specialize** (`Block.prepare`): the same arithmetic and declaration, nothing allocated. Where
    /// no control says the format and this Mac has no ratio for its block's form: its format measured first, then its
    /// preparation in that format only (`Block.Format.Measurement`); a format known, its pieces at once, counted from the
    /// start.
    package static func prepare(file: SafeTensors, codes marker: String, budget: Int,
                                _ declaration: (Arithmetic) -> Block.Declaration) throws -> [Preparation] {
        let (codes, neuralEngine) = (Self.codes(file, marker: marker), CoreAI.neuralEngineInForce)
        let format: Block.Format
        if let f = CoreAI.format {
            format = f
        } else {
            let m = measurement(file: file, codes: codes, neuralEngine: neuralEngine, budget: budget, declaration)
            guard let ratio = m.ratio else { return [.format(m)] }
            format = .chosen(ratio: ratio)
        }
        let arithmetic = planned(codes: codes, neuralEngine: neuralEngine, format: format)
        return try Block.prepare(declaration(arithmetic), files: [file], budget: budget, share: arithmetic.share)
    }

    /// f16 under the guard, or the file's format (the Standard's bf16, the Compact's codes under bf16).
    package var shared: Bool { if case .shared = self { true } else { false } }
    /// Whether the map's products are int8 codes (the Compact), in either format.
    package var codes: Bool {
        switch self {
        case .file(let codes, _): codes
        case .shared(let w, _): w == .codes
        }
    }
    package var share: Block.Share {
        switch self {
        case .file(_, let s), .shared(_, let s): s
        }
    }
    /// The residual stream's element, and the low-rank factors': f16 under the guard, bf16 in the file's format.
    package var element: NDArray.ScalarType { shared ? .float16 : .bfloat16 }
    /// The GPU's format of the blocks' Flow steps: f16 under the guard, or the file's.
    package var format: Block.Format { shared ? .f16 : .file }

    package var description: String {
        let (name, s) = switch self {
        case .file(let codes, let s): (codes ? "compact in the file's format" : "standard", s)
        case .shared(let w, let s): (w == .codes ? "compact" : "standard in f16", s)
        }
        return name + (s == .gpu ? "" : s == .inFlight ? ", the ANE in flight" : ", the ANE told")
    }
}

/// **Core AI, as Siliconed hands it every function**: whether a piece of work may take the Neural Engine, and where Core
/// AI's assets are written.
package enum CoreAI {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var chosen: (neuralEngine: Bool, rows: Int?) = (false, nil)
    /// The switch of the work in hand (`under`), which the process's does not reach until it ends.
    nonisolated(unsafe) private static var held: Bool?

    /// **Whether every render may take the Neural Engine**, the process's switch: the app sets the user's (Settings), a
    /// command its `--neural-engine`. Off until someone says otherwise: a control is judged on the GPU alone, the model's
    /// own arithmetic.
    package static var neuralEngine: Bool {
        get { lock.withLock { chosen.neuralEngine } }
        set { lock.withLock { chosen.neuralEngine = newValue } }
    }

    /// **A control's word on the format** of a DiT written in Flow (`Arithmetic.planned`), in place of the one this Mac's
    /// numbers give (`--format`); `nil` leaves it to the engine.
    package static var format: Block.Format? {
        get { lock.withLock { chosenFormat } }
        set { lock.withLock { chosenFormat = newValue } }
    }
    nonisolated(unsafe) private static var chosenFormat: Block.Format?

    /// **A control's word**: the rows of every function the Neural Engine is told to take, in place of the share the
    /// engine finds by itself (`--neural-engine`); `nil` leaves it to the engine.
    package static var neuralEngineRows: Int? {
        get { lock.withLock { chosen.rows } }
        set { lock.withLock { chosen.rows = newValue } }
    }

    /// **One switch from end to end of a piece of work**: a render computes its text, its denoising and its decoder at
    /// different times, and a preference changed in between would make one image of two arithmetics. The engine's turn
    /// runs one such work at a time, under the process's switch as it is when the work begins (or the work's around it).
    package static func under<T>(_ work: () async throws -> T) async rethrows -> T {
        let before = lock.withLock { () -> Bool? in
            let before = held
            held = held ?? chosen.neuralEngine
            return before
        }
        defer { lock.withLock { held = before } }
        return try await work()
    }

    /// **The debug live switch** (the Machine window's, `silicontrol set debug-live`): whether the renders asked from now
    /// on record their trace (`SiliCore.Stages.tracing`, read by each engine stage as it opens), this Mac's for what it
    /// computes. Off at every launch, and never kept: nothing is recorded unless it is asked.
    package static var debugLive: Bool {
        get { lock.withLock { tracing } }
        set { lock.withLock { tracing = newValue } }
    }
    nonisolated(unsafe) private static var tracing = false

    /// Whether the work computed now may take the Neural Engine: the work's in hand, else the process's switch.
    package static var neuralEngineInForce: Bool { lock.withLock { held ?? chosen.neuralEngine } }

    /// **Where the functions' assets are written** (`Functions.folder`): the user's caches, where everything is written
    /// again when missing — no weight in an asset, its bytes its name. What this Mac measured stays in the engine folder
    /// of `library`'s app space (`<local>/engine`, `ThisMac`, `this-mac.json`), which macOS never purges and which stays on
    /// this Mac when the library moves: in the caches, a purge sent every block back to its unit's trial. Set before a
    /// piece of work computes.
    package static func place(_ library: Library, functions: URL = functions) {
        Functions.folder = functions
        ThisMac.file = library.engineFolder.appendingPathComponent("this-mac.json")
    }

    /// **This app, as the compilations' mark names it** (`markCompiled`): its version and its build, inside the app's own
    /// bundle, and its engine's binary (`silicore-worker`'s UUID); `siliconed` for the command line. The binary because
    /// a worker does not read the specializations another binary of its name wrote — `nilError` at its first call,
    /// `_GenericObjCError` at its first stage, every render (20/11, the M1 Pro: two builds of one number, nothing erased,
    /// a family that rendered no longer did); a build number does not change between two builds of one commit.
    package static let thisApp: String = {
        guard Bundle.main.bundleIdentifier == siliconedBundleIdentifier, let info = Bundle.main.infoDictionary else { return "siliconed" }
        let version = "\(info["CFBundleShortVersionString"] as? String ?? "?") (\(info["CFBundleVersion"] as? String ?? "?"))"
        return EngineWorker.executable.flatMap(binaryUUID).map { "\(version) \($0)" } ?? version
    }()

    /// **The UUID a Mach-O binary carries** (`LC_UUID`), its first slice's in a universal one; nil when it has none.
    static func binaryUUID(_ url: URL) -> String? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        func read(_ offset: UInt64, _ count: Int) -> Data? {
            guard (try? h.seek(toOffset: offset)) != nil, let d = try? h.read(upToCount: count), d.count == count else { return nil }
            return d
        }
        func u32(_ d: Data, _ at: Int, big: Bool = false) -> UInt32 {
            let v = d.subdata(in: at..<at + 4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
            return big ? UInt32(bigEndian: v) : UInt32(littleEndian: v)
        }
        guard let magic = read(0, 8) else { return nil }
        var base: UInt64 = 0
        if u32(magic, 0, big: true) == 0xCAFE_BABE {  // universal: the first slice
            guard let arch = read(8, 20) else { return nil }
            base = UInt64(u32(arch, 8, big: true))
        }
        guard let header = read(base, 32), u32(header, 0) == 0xFEED_FACF else { return nil }
        let count = Int(u32(header, 16)), size = Int(u32(header, 20))
        guard let commands = read(base + 32, size) else { return nil }
        var at = 0
        for _ in 0..<count {
            guard at + 8 <= commands.count else { return nil }
            let (command, length) = (u32(commands, at), Int(u32(commands, at + 4)))
            if command == 0x1B, at + 24 <= commands.count {  // LC_UUID
                return commands.subdata(in: at + 8..<at + 24).map { String(format: "%02X", $0) }.joined()
            }
            guard length > 0 else { return nil }
            at += length
        }
        return nil
    }

    /// **The process's first call of Core AI, paid at its start** (`Functions.witness`): before any stage reads its
    /// floor, so that every floor holds it and no P counts it. A failure said on the standard error, the work after it
    /// left to fail where it would.
    package static func witness() async {
        do {
            guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
            try await Functions.witness(device)
        } catch {
            FileHandle.standardError.write(Data("siliconed: Core AI's first call failed: \(error)\n".utf8))
        }
    }

    package static var functions: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("Siliconed/functions", isDirectory: true)
    }

    /// **The processes that specialize this app's functions**, as Core AI files them (`Functions.specializations`): the
    /// engine's (`silicore-worker`) and the command line's (`siliconed`, the same assets).
    package static let worker = "silicore-worker"
    package static let specializing = [worker, "siliconed"]

    /// **What this Mac's compilations weigh**: the functions' assets and what Core AI specialized of them for each
    /// process of the app, in bytes.
    package static func compiled(_ folder: URL = functions, under root: URL = Functions.caches) -> Int {
        Functions.weight(folder, specializationsOf: specializing, under: root)
    }

    /// **The compilations erased, in the engine's process, between two pieces of work** (`WorkerCall.erase`), nothing
    /// loaded: every asset (`Functions.erase`) and what Core AI specialized of them for each of the app's processes, by
    /// their folders — the app's alone, never another's. Every model's next render writes and specializes again what it
    /// needs, and the preparations' mark goes with them (`markPrepared`): every model is prepared again in the background
    /// from the next launch, the update's erasure and the user's alike. What it freed, in bytes.
    package static func erase(_ folder: URL = functions, under root: URL = Functions.caches) -> Int {
        let freed = Functions.erase(folder) + Functions.eraseSpecializations(of: specializing, under: root)
        try? FileManager.default.removeItem(at: mark(folder, "prepared-for"))
        return freed
    }

    /// **Whether the compilations are another installation's**: `installed` (the app's version and build) is not the one
    /// they were last erased for (`markCompiled`). An asset is named by its bytes, so what no plan of this version names
    /// is known only by building every plan at every shape: the version's change stands for it.
    package static func due(installed: String, folder: URL = functions) -> Bool {
        (try? String(contentsOf: mark(folder), encoding: .utf8)) != installed
    }

    /// The compilations are now `installed`'s: written once the engine erased the others'.
    package static func markCompiled(for installed: String, folder: URL = functions) {
        try? FileManager.default.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? installed.write(to: mark(folder), atomically: true, encoding: .utf8)
    }

    /// **This app on this macOS**, as the preparations' mark names it (`unprepared`): Core AI files what it specialized
    /// under macOS's build (`coreai-cache/<build>`), so an update of either compiles every function again.
    package static var preparedFor: String { "\(thisApp) · \(ProcessInfo.processInfo.operatingSystemVersionString)" }

    /// **Which of `models` are to be prepared** (`AppState.prepareAtLaunch`), each with the version installed
    /// (`WeightFormats.version`): every one when this app or this macOS is not the one the mark names, else those whose
    /// preparation in the background never ended under it in that version (`markPrepared`): an app quit during a
    /// preparation takes it up at its next launch, where it marked at the sending left the other models to their renders
    /// until the next update (03/12/2026, the mini's full pass: three families' first renders 7 to 30 % over their bar);
    /// a model marked by its name alone was never prepared again in another version (04/12/2026, the same pass: one
    /// family of six prepared in the version rendered).
    package static func unprepared(_ models: [(id: String, version: String)], folder: URL = functions) -> [String] {
        let done = Set(prepared(folder))
        return models.filter { !done.contains(entry($0.id, $0.version)) }.map(\.id)
    }

    /// **`model`'s preparation in the background ended for `preparedFor`** in `version` (`WorkerReply.prepared`): the
    /// mark names this app on this macOS on its first line, then the models done, one a line with its version — a model
    /// once, in the version it was last prepared in.
    package static func markPrepared(_ model: String, version: String, folder: URL = functions) {
        let done = prepared(folder), line = entry(model, version)
        guard !done.contains(line) else { return }
        try? FileManager.default.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
        let kept = done.filter { !$0.hasPrefix(model + " ") }
        try? ([preparedFor] + kept + [line]).joined(separator: "\n").write(to: mark(folder, "prepared-for"), atomically: true, encoding: .utf8)
    }

    private static func entry(_ model: String, _ version: String) -> String { "\(model) \(version)" }

    /// The models the mark says done, none when it names another app or macOS.
    private static func prepared(_ folder: URL) -> [String] {
        let lines = (try? String(contentsOf: mark(folder, "prepared-for"), encoding: .utf8))?.components(separatedBy: "\n") ?? []
        guard lines.first == preparedFor else { return [] }
        return lines.dropFirst().filter { !$0.isEmpty }
    }

    /// Beside the functions' folder, not in it: erased with them, it would say nothing.
    private static func mark(_ folder: URL, _ name: String = "compiled-for") -> URL {
        folder.deletingLastPathComponent().appendingPathComponent(name)
    }
}

/// **A tensor handed from one piece of a render to the next on the CPU** (a text's conditioning, a latent): its shape
/// and its values in fp32, which hold what an encoder writes (bf16, f16, f32) bit for bit.
package struct HostTensor: Sendable, Equatable {
    package var shape: [Int]
    package var floats: [Float]
    package init(_ shape: [Int], floats: [Float]) { (self.shape, self.floats) = (shape, floats) }
}

/// A value carried across an isolation boundary its type does not declare it may cross (a closure over the caller's
/// state): the caller waits for the other side, so the value is never used from two places at once.
package struct UncheckedSendable<T>: @unchecked Sendable {
    package let value: T
    package init(_ value: T) { self.value = value }
}
