import CoreAI
import CryptoKit
import Foundation
import Metal

/// **Writing, specializing and loading a function's asset.** An asset is written under `folder`, `name.aimodel`, only
/// when its bytes changed (a rewritten asset is a new source to Core AI's cache, specialized again).
public enum Functions {
    /// Where the assets are written: the client's to choose (the default is the user's caches).
    nonisolated(unsafe) public static var folder: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("SiliCore/functions", isDirectory: true)

    /// The asset `name`, `build` called only when it must be written or checked: a name that carries its bytes' digest is
    /// checked once a process (`named`, or here), then written again only if its file is gone (another process's erase).
    public static func asset(_ name: String, _ build: () throws -> Aicode.Module) throws -> URL {
        let url = folder.appendingPathComponent("\(name).aimodel")
        if let size = lock.withLock({ hashed[name] }), FileManager.default.fileExists(atPath: url.appendingPathComponent("main.hash").path),
           holds(url, size) { return url }
        return try asset(try build(), name)
    }

    /// The asset of `m` as `name`, written only when its bytes changed.
    public static func asset(_ m: Aicode.Module, _ name: String) throws -> URL {
        let url = folder.appendingPathComponent("\(name).aimodel")
        let bytes = m.trimmed().bytecode(), digest = Data(SHA256.hash(data: bytes))
        if (try? Data(contentsOf: url.appendingPathComponent("main.hash"))) != digest || !holds(url, bytes.count) {
            try Aicode.write(bytes, to: url, producer: "SiliCore")
            try form(m, url)
        }
        // Forgotten, every preparation of a process wrote again each module it had already checked: some 0.8 s of the
        // 1.3 s one client's took (the M5 Pro, under `sample`). A name the client chose may bear another module next.
        if name.hasSuffix(Self.name(digest, "")) { lock.withLock { hashed[name] = bytes.count } }
        return url
    }

    /// Whether the bytecode of the asset at `url` is there whole, by its size: `main.hash` alone outlives one lost or cut
    /// short after it was written.
    private static func holds(_ url: URL, _ size: Int) -> Bool {
        (try? FileManager.default.attributesOfItem(atPath: url.appendingPathComponent("main.mlirb").path))?[.size] as? Int == size
    }

    /// **Whether each asset written carries its form** (`SILICORE_FORMS` set): `main.form`, the SHA-256 of its module
    /// without its names (`Aicode.Module.anonymous`) — the same computation in the same order, the same form, whatever
    /// its arguments are called. A maintainer's comparison of two builds' functions reads it; a stage never does.
    public static let forms = ProcessInfo.processInfo.environment["SILICORE_FORMS"] != nil

    private static func form(_ m: Aicode.Module, _ url: URL) throws {
        guard forms else { return }
        try Data(SHA256.hash(data: m.anonymous().trimmed().bytecode())).write(to: url.appendingPathComponent("main.form"))
    }

    /// **The asset of `m` named by its bytes**: `prefix-` and the first 16 bytes of the SHA-256 of its trimmed bytecode,
    /// written only when absent — the same module, the same asset, whatever its client calls it; another, another name
    /// (a share measured on this Mac, `ThisMac`, is that of these bytes).
    public static func named(_ m: Aicode.Module, prefix: String) throws -> String {
        let bytes = m.trimmed().bytecode(), digest = Data(SHA256.hash(data: bytes))
        let name = name(digest, prefix)
        let url = folder.appendingPathComponent("\(name).aimodel")
        if (try? Data(contentsOf: url.appendingPathComponent("main.hash"))) != digest || !holds(url, bytes.count) {
            try Aicode.write(bytes, to: url, producer: "SiliCore")
            try form(m, url)
        }
        lock.withLock { hashed[name] = bytes.count }
        return name
    }

    /// The name `named` gives `m`, nothing written: a plan names the assets of every candidate, the stage writes the
    /// one it loads (`asset`).
    public static func name(_ m: Aicode.Module, prefix: String) -> String { name(Data(SHA256.hash(data: m.trimmed().bytecode())), prefix) }
    private static func name(_ digest: Data, _ prefix: String) -> String { prefix + "-" + digest.prefix(16).map { String(format: "%02x", $0) }.joined() }

    /// **Every asset of `folder` erased**, and what this process wrote of them forgotten (`named`, `asset`: a name it
    /// wrote is not looked for again, and would be handed back gone). An asset is named by its bytes, so what no plan of
    /// a version names is known only by building every plan at every shape: a client erases them all — on an update, or
    /// when its user asks — and the next load writes again what it names, once. Run with nothing loaded from `folder`.
    /// What it erased, in bytes.
    @discardableResult
    public static func erase(_ folder: URL = folder) -> Int {
        let fm = FileManager.default
        var bytes = 0
        lock.withLock {
            for url in (try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] where url.pathExtension == "aimodel" {
                let size = allocated(under: url)
                if (try? fm.removeItem(at: url)) != nil { bytes += size }
            }
            hashed.removeAll()
        }
        return bytes
    }

    /// **Where Core AI keeps what it specialized for the process `name`**: one folder per build of macOS,
    /// `coreai-cache/<build>/<name>` under `root` (the user's caches) — the layout Core AI's documentation gives
    /// (`AIModelCache`) for a process outside a sandbox under the default policy, whose specializations are purgeable.
    /// A process is filed by its name: what one specializes, another specializes again.
    public static func specializations(of name: String, under root: URL = caches) -> [URL] {
        let fm = FileManager.default, cache = root.appendingPathComponent("coreai-cache", isDirectory: true)
        return ((try? fm.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil)) ?? [])
            .map { $0.appendingPathComponent(name, isDirectory: true) }
            .filter { fm.fileExists(atPath: $0.path) }
    }

    /// **What Core AI specialized for the processes `names` erased**, folder by folder — this process's own included, with
    /// nothing of it loaded: it specializes again what it loads next (`RunTests`). A process that no longer runs leaves
    /// its folder behind until macOS updates. Not `AIModelCache.deleteAll`, whose documentation speaks of the cache's
    /// entries: run from one process, it emptied every process's folder of the user's cache, other apps'
    /// included. What it erased, in bytes.
    @discardableResult
    public static func eraseSpecializations(of names: [String], under root: URL = caches) -> Int {
        var bytes = 0
        for url in names.flatMap({ specializations(of: $0, under: root) }) {
            let size = allocated(under: url)
            if (try? FileManager.default.removeItem(at: url)) != nil { bytes += size }
        }
        return bytes
    }

    /// What the assets of `folder` and the specializations of the processes `names` weigh on the disk, in bytes.
    public static func weight(_ folder: URL = folder, specializationsOf names: [String], under root: URL = caches) -> Int {
        let fm = FileManager.default
        let assets = ((try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []).filter { $0.pathExtension == "aimodel" }
        return (assets + names.flatMap { specializations(of: $0, under: root) }).reduce(0) { $0 + allocated(under: $1) }
    }

    /// The user's caches, where Core AI files its specializations.
    public static let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]

    /// What the files under `url` hold on the disk, in bytes: walked once, each file's two values read from what the
    /// walk prefetched (thousands of entries under a process's folder).
    private static func allocated(under url: URL) -> Int {
        let keys: Set<URLResourceKey> = [.totalFileAllocatedSizeKey, .isRegularFileKey]
        guard let walk = FileManager.default.enumerator(at: url, includingPropertiesForKeys: Array(keys)) else { return 0 }
        var bytes = 0
        for case let file as URL in walk {
            guard let values = try? file.resourceValues(forKeys: keys), values.isRegularFile == true else { continue }
            bytes += values.totalFileAllocatedSize ?? 0
        }
        return bytes
    }
    nonisolated(unsafe) private static var hashed: [String: Int] = [:]
    private static let lock = NSLock()

    /// The function `main` of the asset at `url`, specialized for `unit` (`nil`, Core AI's default: every unit allowed,
    /// the combination it finds fastest). Core AI falls back on another unit for what the preferred one cannot run, and
    /// says nothing of where it placed what (measured): a placement shows in the values, not in the API, and a function refused whole in the ANE's memory (`refusal`).
    ///
    /// **A compilation is told** (`Stages.Event.compiling`, `compiled`): an asset Core AI's cache does not hold for these
    /// options (`AIModelCache.model(for:options:)`) is specialized here and its function loaded, seconds where a cached
    /// one loads in milliseconds. What its first call still pays is not counted: 47 ms against 0.5 for a trivial function
    /// on 4096 values, its later calls and a cached one's first alike (the mini).
    public static func load(_ url: URL, unit: ComputeUnitKind? = .gpu) async throws -> InferenceFunction {
        try await loaded(url, unit: unit).function
    }

    /// **`load`, and whether Core AI specialized the function here** rather than handing it from its cache: a load that
    /// compiled is no measure of what loading costs (`Block.move`). `stage`: the stage it loads for (its declaration's
    /// name), which a compilation names.
    ///
    /// **An entry the cache holds and cannot load is specialized again, once** (`refused`), said on the standard error: an
    /// ANE function's program is not in Core AI's entry but at the ANE's daemon, filed by the caller's code signature. A
    /// binary built again under its name finds every entry of the one before and none of its programs, at every launch
    /// until they are erased (the M5 Pro). The entry alone goes: the GPU's load under any signature.
    public static func loaded(_ url: URL, unit: ComputeUnitKind? = .gpu, stage: String? = nil) async throws -> (function: InferenceFunction, compiled: Bool) {
        let options = options(unit), held = Memory.neural()
        if let f = try usable(url, options) {
            if unit == .neuralEngine { refusal(of: url, over: held) }
            return (f, false)
        }
        let t = DispatchTime.now().uptimeNanoseconds
        Stages.tell(.compiling(stage: stage))
        defer { Stages.tell(.compiled(stage: stage, seconds: seconds(since: t))) }
        let f = try main(try await AIModel(contentsOf: url, options: options), url)
        if unit == .neuralEngine { refusal(of: url, over: held) }
        return (f, true)
    }

    /// **A function the ANE's compiler refused, told**, the ANE having held `held` bytes before its load; judged at its first in
    /// the process: loaded again before the first is let go, a function shares its program and adds nothing. Core AI
    /// compiles such a function for the GPU, its calls say nothing of it and its cache keeps it: the ANE's share then runs on the
    /// GPU beside the GPU's own, and is judged slow. A program the ANE takes is memory it holds from its load on, a refused one
    /// none (a transformer's three on the M1 Pro: 425 984, 589 824 and 835 584 bytes, 0 for the one refused). Two functions of one
    /// graph under other names share a program too: the second, loaded beside the first, would be told wrongly.
    private static func refusal(of url: URL, over held: Int) {
        guard lock.withLock({ judged.insert(url.lastPathComponent).inserted }), Memory.neural() == held else { return }
        Stages.tell(.refused(function: url.lastPathComponent))
        FileHandle.standardError.write(Data("SiliCore: \(url.lastPathComponent) refused by the ANE: computed on the GPU\n".utf8))
    }
    nonisolated(unsafe) private static var judged: Set<String> = []

    /// The function of the entry Core AI's cache holds, nil where it holds none or one it refuses to load, then erased and said.
    private static func usable(_ url: URL, _ options: SpecializationOptions) throws -> InferenceFunction? {
        do { return try cached(url, options) } catch where refused(error) {
            FileHandle.standardError.write(Data("SiliCore: \(url.lastPathComponent) refused by Core AI's cache (\(error)): specialized again\n".utf8))
            try AIModelCache.default.deleteEntry(for: url, options: options)
            return nil
        }
    }

    /// **Whether `s` is ready for its load**: the GPU's on the cache's word, any other loaded and let go — the cache says
    /// present an entry whose program the ANE's daemon lost (`loaded`), and its stage would compile it as it opens.
    static func ready(_ s: Specialization) throws -> Bool {
        let options = options(s.unit)
        if s.unit == .gpu { return (try? AIModelCache.default.model(for: s.asset, options: options)) != nil }
        let held = Memory.neural(), f = try usable(s.asset, options)
        if f != nil, s.unit == .neuralEngine { withExtendedLifetime(f) { refusal(of: s.asset, over: held) } }
        return f != nil
    }

    /// The function of the entry Core AI's cache holds, if any. Apart from `usable`, so that a model that does not load is let
    /// go before its entry is erased: held, Core AI refuses the deletion (`failedToPurge`, « assets still in use »).
    private static func cached(_ url: URL, _ options: SpecializationOptions) throws -> InferenceFunction? {
        guard let model = try? AIModelCache.default.model(for: url, options: options) else { return nil }
        return try main(model, url)
    }

    /// All Core AI says of an entry whose program the ANE's daemon does not hold (`_GenericObjCError.nilError`).
    private static func refused(_ error: any Error) -> Bool { "\(type(of: error))" == "_GenericObjCError" && "\(error)" == "nilError" }

    /// **A function to specialize before its stage opens** (`Stage.prepare`): its asset, written, the unit its stage
    /// loads it for, and B, under which its stage was planned (its first call's, `specialize`).
    public struct Specialization: Hashable, Sendable {
        public let asset: URL
        public let unit: ComputeUnitKind?
        public let budget: Int
        public init(_ asset: URL, unit: ComputeUnitKind?, budget: Int) { (self.asset, self.unit, self.budget) = (asset, unit, budget) }
    }

    /// **`s` specialized ahead of its load, nothing kept** (`AIModel.specialize`): its load then finds it in Core AI's
    /// cache, as any function specialized before; a compilation told as `load` tells one, a function the cache holds a
    /// lookup, and a load off the GPU (`ready`). The ANE's program is compiled here, not at the load: measured on the M1 Pro, four ANE functions
    /// never compiled on that Mac specialized in 5.55 s, then loaded by another process in 0.017 s, against 4.92 s for
    /// four never specialized. A function off the ANE is then called once (`firstCall`), inside the compilation told.
    ///
    /// A function Core AI's cache holds is not called: its first call was made when it was specialized. Metal's cache
    /// emptied under a full one of Core AI (the system's purge when the disk runs short, a cleaner) is then paid once,
    /// by the first run of the stages, which fills it again for every process after — 8.5 s on the mini (`firstCall`).
    /// Calling on every hit would load and call each GPU function at the first run of each key in each process of the
    /// engine, on every launch, for a case that costs one run (decided).
    public static func specialize(_ s: Specialization) async throws {
        let options = options(s.unit)
        if try ready(s) { return }
        let t = DispatchTime.now().uptimeNanoseconds
        Stages.tell(.compiling(stage: nil))
        defer { Stages.tell(.compiled(stage: nil, seconds: seconds(since: t))) }
        let model = try await AIModel.specialize(contentsOf: s.asset, options: options)
        guard s.unit != .neuralEngine else { return }
        let f = try main(model, s.asset)
        await firstCalls.next { await firstCall(f, s) }
    }

    /// **The first calls one after the other**, their functions specialized side by side (`Preparation.run(front:)`): each
    /// judges its memory on the footprint before it, which another's buffers would move under it. What the functions
    /// specialized meanwhile add (15 MiB for three) lies in its margin.
    private static let firstCalls = OneByOne()
    private actor OneByOne {
        private var last: Task<Void, Never>?
        func next(_ work: @escaping @Sendable () async -> Void) async {
            let before = last
            let mine = Task {
                await before?.value
                await work()
            }
            last = mine
            await mine.value
        }
    }

    /// **A GPU function's first call, made by its preparation**: Metal compiles its pipelines at a function's very first
    /// call, not at its specialization nor its load, and keeps them in the user's Metal cache (`DARWIN_USER_CACHE_DIR/
    /// com.apple.metal`, apart from Core AI's, which its erasure leaves), for every process after. Measured on
    /// the M5 Pro: a function never called, 19 ms at its first call (64 × 64) and 34 ms (a product [512, 2048] · [2048,
    /// 2048]) against 0.7 and 1.6 at the next ones, in a new process too; called once by another process, 1.7 and 3.2; the
    /// ANE pays nothing. A client's chain of stages prepared (a transformer of 6 billion weights in bf16, 1024² of its
    /// work), that cache empty: its first run 8.5 s over its next one, 0.09 s with the cache as it was. Core AI offers no
    /// warming but a call.
    ///
    /// The call reads zeros: one buffer, as long as the longest input, that every input reads as a view of its own over
    /// it (read alone, overlapping); its outputs Core AI's own. No weight read: the values matter nothing, the shapes do.
    /// What it holds — that buffer and the outputs, the function's working memory besides — lies within what its stage
    /// opens with (an input is a tensor of its arena or a weight of a group the arena holds; Core AI takes a function's
    /// working memory at its second call, `BandStage.read`), which the preparation judged under B on the resting floor;
    /// the buffer and the outputs are counted over the footprint before it, and a call that would pass B is not made,
    /// said: the stage's first run pays it. A call that fails is said and leaves the specialization done.
    static func firstCall(_ f: InferenceFunction, _ s: Specialization) async {
        func say(_ why: String) {
            FileHandle.standardError.write(Data("SiliCore: \(s.asset.lastPathComponent) not called ahead: \(why)\n".utf8))
        }
        let d = f.descriptor
        func arrays(_ names: [String], _ of: (String) -> InferenceValue.Descriptor?) -> [(String, NDArrayDescriptor)]? {
            var all: [(String, NDArrayDescriptor)] = []
            for n in names {
                guard case .ndArray(let a)? = of(n), !a.hasDynamicShape else { return nil }
                all.append((n, a))
            }
            return all
        }
        guard let inputs = arrays(d.inputNames, d.inputDescriptor(of:)), let outputs = arrays(d.outputNames, d.outputDescriptor(of:)) else { return }
        let read = inputs.map(\.1.minimumByteCount).max() ?? 0, written = outputs.map(\.1.minimumByteCount).reduce(0, +)
        let need = Memory.footprint() + Arena.aligned(max(read, 1)) + written + Stage.margin
        guard need <= s.budget else { return say("\(Memory.mib(need)) past B \(Memory.mib(s.budget))") }
        do {
            let (device, stream) = try caller()
            guard let buffer = device.makeBuffer(length: Arena.aligned(max(read, 1)), options: .storageModeShared) else { throw Failure("no buffer of \(read) bytes") }
            memset(buffer.contents(), 0, buffer.length)
            let views = Dictionary(uniqueKeysWithValues: inputs.map { ($0.0, View(buffer: buffer, type: $0.1.scalarType, shape: $0.1.shape, strides: $0.1.preferredStrides)) })
            _ = try await Run.encode(f, stream, inputs: views, outputs: [])
            await Run.finish(stream)
        } catch {
            say("\(error)")
        }
    }

    /// The device and the stream of the preparation's first calls, made once.
    private static func caller() throws -> (MTLDevice, SerialStream) {
        try lock.withLock {
            if let calling { return calling }
            guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw Failure("no Metal device") }
            calling = (device, SerialStream(commandQueue: queue))
            return calling!
        }
    }
    nonisolated(unsafe) private static var calling: (MTLDevice, SerialStream)?

    private static func options(_ unit: ComputeUnitKind?) -> SpecializationOptions {
        unit.map { SpecializationOptions(preferredComputeUnitKind: $0) } ?? .default
    }

    private static func main(_ model: AIModel, _ url: URL) throws -> InferenceFunction {
        guard let f = try model.loadFunction(named: "main") else { throw Failure("\(url.lastPathComponent): no function main") }
        return f
    }

    /// **The process's first call of Core AI, paid once, before any floor is read**: `y = x + x` on 64 × 64 f16 loaded and
    /// called on the GPU, then on the ANE, and let go. Called at a process's start (a client's worker, its command line, the
    /// tests on the chip), it lies in every stage's floor and in no term of P. Once a process: a second call waits for the first's.
    ///
    /// Measured on the mini, a trivial GPU function on 128 × 256 f16, each in a fresh process: the first +61.5 MiB,
    /// the next +0.7 and +1.9; past the witness (+58.7), the first +1.5. **Of that first cost ≈ 22 MiB stay and ≈ 36 come
    /// and go**: idle 2.5 s, the footprint gives back 36.2 MiB, and the next call of any function takes them again (+37.7),
    /// the witness's functions held or not — Core AI's own, while it computes.
    ///
    /// **The witness waits for them to leave** (`settle`): the driver's memory for its command buffers, in the graphics
    /// ledger and in no allocation — 36 to 44 MiB, given back 1.0 to 1.5 s after the witness's last command buffer
    /// (on the M5 Pro, the ledger 44.8 MiB, then 0.5 to 8.5, Metal's allocations 0.4). Read at once, the
    /// first stage's floor held them and no later floor did: of three runs of a block in one process, the first's floor
    /// and peak 31 to 46 MiB above the two others', for each of five clients' blocks. Paid once a process.
    public static func witness(_ device: MTLDevice) async throws {
        let task = lock.withLock { () -> Task<Void, Error> in
            if let witnessed { return witnessed }
            let t = Task {
                // A failure is not kept: the next stage tries again.
                do { try await call(device) } catch { lock.withLock { witnessed = nil }; throw error }
                await settle(device)
            }
            witnessed = t
            return t
        }
        try await task.value

        @Sendable func call(_ device: MTLDevice) async throws {
            let shape = [64, 64], bytes = 64 * 64 * 2
            var m = Aicode.Module(arguments: [("x", Aicode.tensor(shape, .f16))])
            m.outputs = [("y", m.body.binary(.add, m.argument("x"), m.argument("x")))]
            let asset = folder.appendingPathComponent("\(try named(m, prefix: "witness")).aimodel")
            guard let queue = device.makeCommandQueue() else { throw Failure("no command queue") }
            let stream = SerialStream(commandQueue: queue)
            // The GPU's operands on the heap, the ANE's surfaces of their own (`Arena.take(surface:)`).
            let arena = try Arena(device, bytes: 4 * Arena.aligned(bytes), apart: 2 * Arena.aligned(bytes))
            let (x, y) = (arena.take(bytes), arena.take(bytes))
            let (sx, sy) = (arena.take(surface: shape, element: 2), arena.take(surface: shape, element: 2))
            for k in [x, sx] { memset(arena.pointer(k), 0, bytes) }
            func view(_ k: Int) -> View { View(buffer: arena.buffer(k), type: .float16, shape: shape, surface: arena.surface(k)) }
            let gpu = try await load(asset, unit: .gpu)
            try await Run.call(gpu, stream, inputs: ["x": view(x)], outputs: [("y", view(y))])
            let ane = try await load(asset, unit: .neuralEngine)
            try await Run.neural(ane, inputs: ["x": view(sx)], outputs: [("y", view(sy))])
            withExtendedLifetime((gpu, ane, stream, arena)) {}
        }

        /// The driver's memory for the witness's command buffers, which no allocation holds, given back before any floor
        /// is read: the graphics ledger within 16 MiB of what Metal still has allocated, 2 s at most.
        @Sendable func settle(_ device: MTLDevice) async {
            let t = DispatchTime.now().uptimeNanoseconds
            while Memory.graphics() > device.currentAllocatedSize + (16 << 20) && seconds(since: t) < 2 {
                try? await Task.sleep(for: .milliseconds(2))
            }
        }
    }
    nonisolated(unsafe) private static var witnessed: Task<Void, Error>?

    /// Seconds since `t` (`DispatchTime.now().uptimeNanoseconds`).
    public static func seconds(since t: UInt64) -> Double { Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9 }
}
