import CoreAI
import Foundation
import os

/// **What this Mac measured, kept**: what no query gives and no paper predicts, measured once here and read by every plan
/// after. Four tables, held in memory as this value and kept as observations (`Observations`, a SQLite file beside
/// `Functions.folder`, `this-mac.sqlite`): each change a plan's close or a judgment makes is appended as a row, never
/// rewritten, and the value is what the rows say replayed in the order they were posted.
///
///     stages      by a stage's key (`Stage.key`): Core AI's share read under its functions, or the fuse's mark with its
///                 engine and the B it was taken under; the reserve; the extent its kin is bounded by (`StageMeasure`)
///     curves      by a block's key: what its last runs measured of its share's curve (`Block.Curve`)
///     formats     by a block's form (`Block.Format.key`): the GPU's rate in f16 under the guard against its rate in the
///                 file's format (`Ratio`)
///     capacities  by arithmetic (the ANE reads codes or f16): the ANE's rate against the GPU's beside it, the GPU's alone
///                 against its own beside the ANE (`Capacity`); three at most, never let go
///
/// **One Mac, one system**: Core AI's kernels and Metal's change with the OS, so a row holds under the Mac's model and the
/// system's build it was observed under (`ThisMac.system`, the row's context); a block's rows, its ratios and its
/// capacities, under the power source too (`Observations.Context`); the fuse's marks, under the engine's build.
/// **Bounded** by `Observations` (the latest rows of each key, the keys observed least recently gone past 64 MiB): what
/// goes only makes a plan more prudent or measures again. Nothing is read from the disk during a plan's calls: the rows
/// are in memory, read again at each `flush`.
/// **A key carries the weights' identity**: a function's is its asset's name, which its client derives from what the
/// asset computes (its shapes); a block's ANE share, the block's key, likewise.
public struct ThisMac: Sendable, Equatable {
    /// What each stage's functions held, by the stage's key (`Stage.key`).
    public private(set) var stages: [String: StageMeasure] = [:]
    /// What a block's last runs measured of its share's curve, by its key, the oldest first (`Block.openingUnits`).
    private(set) var curves: [String: [Block.Curve]] = [:]
    /// A block's own κ (`Capacity.alone`), by its key, once it ran at 0 rows here (`Block.alone(own:arithmetic:)`).
    public private(set) var alones: [String: Double] = [:]
    /// The GPU's ratio by a block's form (`Block.Format.key`): no entry, never measured here.
    public private(set) var formats: [String: Ratio] = [:]
    /// **What this Mac's ANE does beside its GPU, by arithmetic** (`Block.arithmetic`).
    public var capacities: [String: Capacity] = [:]
    /// The stages whose extent is of each kin (`Stage.Extent.kin`): where a form's kin is found, none other looked at.
    /// Not kept: built from `stages`.
    /// An operation's seconds alone (`Ceiling`), by its key: this system's, under this power source.
    public private(set) var operations: [String: Double] = [:]
    private var kins: [String: Set<String>] = [:]

    public init() {}

    /// **A stage's functions as this Mac read them** (`Stage.key`). `reading`: Core AI's share under them, its largest
    /// (the hint a height is chosen on, `Stage.estimates`); −1, the fuse stopped the process under them, a mark that
    /// holds for `engine`, the engine that took it, and under a B no larger than `under` (`reading(_:engine:budget:)`).
    /// `reserve`: what Core AI's share grew past the stage's first signal, at its largest (`Stage.signal`). `extent`: what
    /// the functions of its reading held, the same names at any shapes (`Stage.Extent`): a form never read is bounded
    /// from its kin's readings.
    public struct StageMeasure: Codable, Sendable, Equatable {
        public var reading: Int?
        public var engine: String?
        public var under: Int?
        public var reserve: Int?
        public var extent: Stage.Extent?
        /// What the engine predicted the functions would hold when the reading was kept (`Stage.estimates`: a reading
        /// of its own earlier, or a bound scaled from its kin's); nil, none was predicted. Not part of what a plan reads.
        public var predicted: Int?
        public init(reading: Int? = nil, engine: String? = nil, under: Int? = nil, reserve: Int? = nil, extent: Stage.Extent? = nil, predicted: Int? = nil) {
            (self.reading, self.engine, self.under, self.reserve, self.extent, self.predicted) = (reading, engine, under, reserve, extent, predicted)
        }
    }

    /// **The GPU's rate in f16 under the guard over its rate in the file's format**, of a block's form: what fixes a
    /// block's format while it is open (`Block.Format.chosen`). Two ways of one product are kept the same way
    /// (`OneRowProduct`).
    public struct Ratio: Codable, Sendable, Equatable {
        public var ratio: Double
    }

    /// **An arithmetic's capacities on this Mac**: `ratio`, the ANE's rate against the GPU's beside it, FLOP for FLOP
    /// over a cycle's shared steps, smoothed from block to block — the share a block never run here starts at,
    /// S · ratio / (1 + ratio): each step's own ratio lies within ±10 % of the cycle's (on the M5 Pro, two
    /// transformers of 6 and 13 billion weights, 0.29 to 0.39), less than a unit of the share apart. `alone`, κ: the GPU's
    /// rate alone against its rate beside the ANE, over the steps it shares — what predicts a block's cycle at 0 rows from
    /// its cycles at a share — T(0), the GPU's rows beside the ANE over every row and divided by κ, plus its own steps
    /// (`Block.zero`) —, measured where a block runs at 0, smoothed from block to block; not known yet, at its bound
    /// (`Block.aloneAtMost`), the share of none visited only where it could win with it. Kept by block (`alones`), and here by
    /// arithmetic for the blocks that never ran at 0, which it predicts where it is 1 at most (`Block.alone(own:arithmetic:)`): 1.24 on the M5 Pro, 1.00 on the M1 Pro (a transformer of 6 billion weights on its codes
    /// at 4096 rows: its GPU beside the ANE at 2048 rows, 13.01 s for every row, against 16.14 − 3.15 at 0), where the share
    /// of none measured on each key cost two cycles of eight at 16.8 and 16.1 s against 8.45 at the share.
    public struct Capacity: Codable, Sendable, Equatable {
        public var ratio: Double? = nil
        public var alone: Double? = nil
        public init(ratio: Double? = nil, alone: Double? = nil) { (self.ratio, self.alone) = (ratio, alone) }
    }

    /// The key of a function's share: its unit and its asset's name.
    public static func shareKey(asset: String, unit: ComputeUnitKind) -> String { (unit == .neuralEngine ? "ane " : "gpu ") + asset }

    // MARK: - What a plan reads

    /// **The reading under `key` as `engine` takes it under `budget`**: a −1 its own (`engine`), taken under a B no
    /// smaller (`under`); another engine's −1, or one taken under a smaller B than `budget`, nil, as never read, so
    /// that the functions are tried once more. No `budget`: the mark holds.
    public func reading(_ key: String, engine: String = ThisMac.engine, budget: Int? = nil) -> Int? {
        guard let s = stages[key], let r = s.reading else { return nil }
        guard r == -1 else { return r }
        if s.engine != engine { return nil }
        if let budget, let under = s.under, budget > under { return nil }
        return r
    }

    /// What Core AI's share grew past the first signal of `key`'s functions (`Stage.signal`); nil, never read here.
    public func reserve(_ key: String) -> Int? {
        return stages[key]?.reserve
    }

    /// **How the ANE changed since the block of `key` last measured it** (`Block.openingUnits`): what a curve's ANE seconds are
    /// scaled by, from the last curve another block of its arithmetic kept since — against that block's own before, so that
    /// what sets two blocks' rates apart is not taken for a change; where it had none, against the curve scaled. Nil: no
    /// other block measured since.
    func change(of arithmetic: String, since key: String) -> ((Block.Curve) -> Double)? {
        guard let last = curves[key]?.last?.at else { return nil }
        let others = curves.filter { $0.key != key && $0.value.last?.arithmetic == arithmetic }.values
        guard let other = others.max(by: { $0.last!.at < $1.last!.at }), let now = other.last, now.at > last else { return nil }
        let before = other.last { $0.at <= last }?.ratio
        return { (before ?? $0.ratio) / now.ratio }
    }

    /// The GPU's ratio kept for a block's form (`Block.Format.key`); nil, never measured here.
    public func ratio(_ key: String) -> Double? {
        return formats[key]?.ratio
    }

    /// **The readings of `extent`'s kin** (`Stage.Extent.kin`, the same elements' names): each stage of that kin read
    /// here (a reading of no engine's mark), with its extent — the others never looked at. 
    func kin(of extent: Stage.Extent) -> [(key: String, reading: Int, extent: Stage.Extent)] {
        (kins[extent.kin] ?? []).compactMap { key in
            guard let s = stages[key], let r = s.reading, r >= 0, let e = s.extent else { return nil }
            return (key, r, e)
        }
    }

    // MARK: - What a run keeps

    /// **A reading kept at its largest** (`Stage.keep`), of a stage run under `budget`; over `engine`'s own −1 that
    /// still holds under it nothing (a stage closing while the fuse marks), over another's −1, or one taken under a smaller
    /// B, the reading, the mark gone. `extent`, what its functions held, kept beside it whatever the reading.
    public mutating func keep(reading share: Int, under key: String, extent: Stage.Extent? = nil, engine: String = ThisMac.engine,
                              budget: Int? = nil, predicted: Int? = nil) {
        var s = stages[key] ?? StageMeasure()
        let old = reading(key, engine: engine, budget: budget)
        if old != -1 {
            (s.reading, s.engine, s.under) = (max(old ?? 0, max(share, 0)), nil, nil)
            s.predicted = predicted
        }
        if let extent { s.extent = extent }
        put(key, s)
    }

    /// **The fuse stopped the process under `key`'s functions** (`Stage.fused`), run under `budget`: −1, `engine`'s
    /// mark, and the B it holds under.
    public mutating func fuse(_ key: String, engine: String = ThisMac.engine, budget: Int? = nil) {
        var s = stages[key] ?? StageMeasure()
        (s.reading, s.engine, s.under) = (-1, engine, budget)
        put(key, s)
    }

    /// A reserve kept at its largest.
    public mutating func keep(reserve: Int, under key: String) {
        var s = stages[key] ?? StageMeasure()
        s.reserve = max(s.reserve ?? reserve, reserve)
        put(key, s)
    }

    /// A block's curve kept, its latest ones only.
    mutating func keep(curve: Block.Curve, under key: String) { curves[key] = ((curves[key] ?? []) + [curve]).suffix(Observations.perKey) }

    /// A block's own κ kept, smoothed.
    public mutating func keep(alone: Double, under key: String) { alones[key] = Block.smoothing(alones[key], alone) }

    /// The seconds an operation takes alone (`Ceiling`).
    public mutating func keep(seconds: Double, operation key: String) { operations[key] = seconds }

    /// A block's form's ratio kept.
    public mutating func keep(ratio: Double, under key: String) { formats[key] = Ratio(ratio: ratio) }

    /// A stage's record put, its kin's index kept with it.
    private mutating func put(_ key: String, _ s: StageMeasure?) {
        if let kin = stages[key]?.extent?.kin {
            kins[kin]?.remove(key)
            if kins[kin]?.isEmpty == true { kins[kin] = nil }
        }
        stages[key] = s
        if let kin = s?.extent?.kin { kins[kin, default: []].insert(key) }
    }

    // MARK: - This engine, this system

    /// **This engine, as a mark of the fuse names it**: the UUID of the binary its code runs in (`LC_UUID`, read from the
    /// Mach-O header of its own code in memory). Every build is a binary of its own: an engine changed is a UUID changed,
    /// whatever the version its client gives itself (two builds of one number differ). `""` where it has none.
    /// A mark holds for the engine that took it alone: a new one tries the functions once more, on every Mac — what
    /// stopped the fuse may have been the engine's own fault, since corrected (decided, after a mark of the
    /// M1 Pro left a block's functions 2 % slower for good). Under a larger B than it was taken under, a mark is no
    /// reading either, the one thing kept that depends on B (decided).
    public static let engine: String = {
        let header = #dsohandle
        // mach_header_64: magic, cputype, cpusubtype, filetype, ncmds (16), sizeofcmds, flags, reserved; then the commands.
        guard header.load(as: UInt32.self) == 0xFEED_FACF else { return "" }
        let count = Int(header.load(fromByteOffset: 16, as: UInt32.self))
        var at = 32
        for _ in 0..<count {
            let (command, size) = (header.load(fromByteOffset: at, as: UInt32.self), Int(header.load(fromByteOffset: at + 4, as: UInt32.self)))
            if command == 0x1B {  // LC_UUID
                return (0..<16).map { String(format: "%02X", header.load(fromByteOffset: at + 8 + $0, as: UInt8.self)) }.joined()
            }
            guard size > 0 else { break }
            at += size
        }
        return ""
    }()

    /// The Mac's model and the system's version and build: what a measure holds for.
    public static let system: String = {
        func sysctl(_ name: String) -> String {
            var size = 0
            sysctlbyname(name, nil, &size, nil, 0)
            var bytes = [CChar](repeating: 0, count: max(size, 1))
            sysctlbyname(name, &bytes, &size, nil, 0)
            return String(decoding: bytes.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(sysctl("hw.model")) macOS \(v.majorVersion).\(v.minorVersion).\(v.patchVersion) (\(sysctl("kern.osversion")))"
    }()


    // MARK: - As observations

    /// The kinds of rows, each its own key (`kind name`) so that the latest rows of one never push out another's.
    private enum Row {
        static let reading = "reading", fuse = "fuse", reserve = "reserve", extent = "extent"
        static let curve = "curve", ratio = "ratio", capacityRatio = "capacity ratio", capacityAlone = "capacity alone"
        static let blockAlone = "alone", operation = "operation"
    }

    /// The context of a kind of row: what holds under any power source and any engine (a stage's memory), what the engine
    /// that took it alone holds for (the fuse's mark), what holds under the power source it was measured on (rates).
    private static func context(_ kind: String, power: String) -> Observations.Context {
        switch kind {
        case Row.reading, Row.reserve, Row.extent: Observations.Context(system: system, power: "any", engine: "any")
        case Row.fuse: Observations.Context(system: system, power: "any", engine: engine)
        default: Observations.Context(system: system, power: power, engine: "any")
        }
    }

    /// **This value as the rows say**: those of this system, under this power source or any, replayed in the order they were
    /// posted — a reading and a reserve only rise (two processes' writes cross: the largest stands), a fuse's mark stands
    /// until a reading replaces it.
    static func replayed(_ rows: [Observations.Record], power: String) -> ThisMac {
        var m = ThisMac()
        for r in rows {
            let parts = r.context.split(separator: "|", omittingEmptySubsequences: false)
            guard parts.count == 3, parts[1] == "any" || parts[1] == power, r.key.hasPrefix(r.kind + " ") else { continue }
            let name = String(r.key.dropFirst(r.kind.count + 1))
            if r.kind.hasPrefix("capacity") {
                var c = m.capacities[name] ?? Capacity()
                if r.kind == Row.capacityRatio { c.ratio = r.observed } else { c.alone = r.observed }
                m.capacities[name] = c
                continue
            }
            switch r.kind {
            case Row.reading:
                var s = m.stages[name] ?? StageMeasure()
                (s.reading, s.engine, s.under) = (max(s.reading.map { max($0, 0) } ?? 0, Int(r.observed)), nil, nil)
                s.predicted = r.predicted.map { Int($0) }
                m.put(name, s)
            case Row.fuse:
                var s = m.stages[name] ?? StageMeasure()
                (s.reading, s.engine, s.under) = (-1, String(parts[2]), r.observed < 0 ? nil : Int(r.observed))
                m.put(name, s)
            case Row.reserve:
                var s = m.stages[name] ?? StageMeasure()
                s.reserve = max(s.reserve ?? 0, Int(r.observed))
                m.put(name, s)
            case Row.extent:
                guard let d = r.detail?.data(using: .utf8), let e = try? JSONDecoder().decode(Stage.Extent.self, from: d) else { continue }
                var s = m.stages[name] ?? StageMeasure()
                s.extent = e
                m.put(name, s)
            case Row.curve:
                guard let d = r.detail?.data(using: .utf8), let c = try? JSONDecoder().decode(Block.Curve.self, from: d) else { continue }
                m.keep(curve: c, under: name)
            case Row.blockAlone:
                m.alones[name] = r.observed
            case Row.operation:
                m.operations[name] = r.observed
            case Row.ratio:
                m.formats[name] = Ratio(ratio: r.observed)
            default: break
            }
        }
        return m
    }

    /// **What changed from `before` to this**, as rows to append: only what differs, so a write that changes nothing posts
    /// nothing.
    func rows(since before: ThisMac) -> [(kind: String, key: String, observed: Double, predicted: Double?, detail: String?)] {
        var out: [(kind: String, key: String, observed: Double, predicted: Double?, detail: String?)] = []
        func add(_ kind: String, _ key: String, _ observed: Double, predicted: Int? = nil, _ detail: String? = nil) {
            out.append((kind, kind + " " + key, observed, predicted.map(Double.init), detail))
        }
        for (key, s) in stages.sorted(by: { $0.key < $1.key }) {
            let was = before.stages[key]
            if (s.reading, s.engine, s.under) != (was?.reading, was?.engine, was?.under), let r = s.reading {
                if r == -1 { add(Row.fuse, key, Double(s.under ?? -1)) } else { add(Row.reading, key, Double(r), predicted: s.predicted) }
            }
            if s.reserve != was?.reserve, let r = s.reserve { add(Row.reserve, key, Double(r)) }
            if s.extent != was?.extent, let e = s.extent, let data = try? Self.encoded(e) { add(Row.extent, key, 0, String(decoding: data, as: UTF8.self)) }
        }
        for (key, kept) in curves.sorted(by: { $0.key < $1.key }) {
            let was = before.curves[key] ?? []
            for c in kept where !was.contains(c) {
                if let data = try? Self.encoded(c) { add(Row.curve, key, Double(c.ended), predicted: c.opened, String(decoding: data, as: UTF8.self)) }
            }
        }
        for (key, a) in alones.sorted(by: { $0.key < $1.key }) where a != before.alones[key] { add(Row.blockAlone, key, a) }
        for (key, s) in operations.sorted(by: { $0.key < $1.key }) where s != before.operations[key] { add(Row.operation, key, s) }
        for (key, r) in formats.sorted(by: { $0.key < $1.key }) where r != before.formats[key] { add(Row.ratio, key, r.ratio) }
        for (key, c) in capacities.sorted(by: { $0.key < $1.key }) {
            if let r = c.ratio, r != before.capacities[key]?.ratio { add(Row.capacityRatio, key, r) }
            if let a = c.alone, a != before.capacities[key]?.alone { add(Row.capacityAlone, key, a) }
        }
        return out
    }

    private static func encoded<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(value)
    }

    // MARK: - The store

    /// Where it is kept: the client's to choose; nil, `this-mac.sqlite` beside `Functions.folder`.
    nonisolated(unsafe) public static var file: URL? = nil
    public static var url: URL { file ?? Functions.folder.deletingLastPathComponent().appendingPathComponent("this-mac.sqlite") }

    /// **The rows of the file at `url`, opened once for the process** (again where `file` moved), what they say as a value
    /// (`base`), what the process keeps for its next write (`pending`, `later`), and what `current` last gave over both.
    nonisolated(unsafe) private static var store: (path: String, observations: Observations?, triedAt: UInt64)?
    nonisolated(unsafe) private static var base: ThisMac?
    nonisolated(unsafe) private static var pending: [@Sendable (inout ThisMac) -> Void] = []
    nonisolated(unsafe) private static var given: (generation: Int, mac: ThisMac)?
    /// Bumped at each change of what `current` gives: rows read again, a change pending or written.
    nonisolated(unsafe) private static var generation = 0
    private static let lock = NSLock()
    /// One writer at a time in the process: a reading kept at its largest is decided on what the rows said just before.
    private static let writing = NSLock()

    /// Nanoseconds between two openings a read tries on a file that does not open: one another process holds makes an
    /// opening wait up to ten seconds.
    private static let retry: UInt64 = 3_000_000_000

    /// Under `lock`: the rows of the file, nil where it cannot be opened (a measure is then none, as with no file), tried
    /// again at each write (`writing`), or at a read once `retry` has passed.
    private static func observations(writing: Bool = false) -> Observations? {
        let path = url.path
        if let store, store.path == path {
            if let rows = store.observations { return rows }
            if !writing, DispatchTime.now().uptimeNanoseconds - store.triedAt < retry { return nil }
        }
        let rows = opened(url)
        store = (path, rows, DispatchTime.now().uptimeNanoseconds)
        base = nil
        given = nil
        generation += 1
        return rows
    }

    /// **The file's rows; a damaged file put aside and a new one begun** (`<file>.damaged`, one kept): never opened again, it
    /// would leave every later process without a reading, nor a mark of the fuse. What it held is measured again.
    private static func opened(_ url: URL) -> Observations? {
        do { return try Observations(at: url) } catch Observations.Failure.damaged(let why) {
            Logger(subsystem: "SiliCore", category: "this-mac").error("\(url.path, privacy: .public): \(why, privacy: .public); put aside, begun again")
            let aside = url.path + ".damaged"
            try? FileManager.default.removeItem(atPath: aside)
            guard rename(url.path, aside) == 0 else { return nil }
            for beside in ["-wal", "-shm"] { try? FileManager.default.removeItem(atPath: url.path + beside) }
            return try? Observations(at: url)
        } catch { return nil }
    }

    /// Under `lock`: the value the rows say.
    private static func rebuilt() -> ThisMac {
        if let base, store?.observations != nil { return base }
        let rows = observations()
        if let base { return base }
        let m = rows.map { replayed($0.records(system: system), power: Observations.Context.powerSource()) } ?? ThisMac()
        base = m
        return m
    }

    /// **What this Mac measured under this system**, what the process will keep at its next write over it (`later`).
    public static var current: ThisMac {
        let (base, waiting, at, given) = lock.withLock { (rebuilt(), pending, generation, given) }
        if waiting.isEmpty { return base }
        if let given, given.generation == at { return given.mac }
        var m = base
        for change in waiting { change(&m) }
        lock.withLock { if generation == at { self.given = (at, m) } }
        return m
    }

    /// `change` kept at the process's next write (`update`), seen by `current` from now on.
    public static func later(_ change: @escaping @Sendable (inout ThisMac) -> Void) {
        lock.withLock {
            pending.append(change)
            generation += 1
        }
    }

    /// What waits for a write, written; and the rows other processes posted, read.
    public static func flush() { try? update { _ in } }

    /// **`change` written at once**, over what the rows say, with what waited for this write (`later`): the rows that
    /// differ appended and posted in one transaction (`Observations.flush`), which reads what the other processes posted
    /// first and keeps what they wrote beside ours — nothing is rewritten, so nothing of a neighbour is lost.
    public static func update(_ change: (inout ThisMac) -> Void) throws {
        writing.lock()
        defer { writing.unlock() }
        guard let rows = lock.withLock({ observations(writing: true) }) else { throw Failure("\(url.path): cannot open") }
        try rows.flush()
        let (waiting, power) = lock.withLock { base = nil; return (pending, Observations.Context.powerSource()) }
        let before = lock.withLock { rebuilt() }
        var mine = before
        for c in waiting { c(&mine) }
        change(&mine)
        let changed = mine.rows(since: before)
        for r in changed {
            rows.note(r.key, kind: r.kind, observed: r.observed, predicted: r.predicted, detail: r.detail, context: context(r.kind, power: power))
        }
        // What waited is in the rows from here on, posted or not (`Observations.flush` keeps what it could not post): left
        // waiting too, a write that fails would have it applied twice.
        lock.withLock {
            pending.removeFirst(waiting.count)
            // Nothing appended: the rows still say `before`, replayed once.
            if !changed.isEmpty { base = mine }
            given = nil
            generation += 1
        }
        guard !changed.isEmpty else { return }
        defer {
            lock.withLock {
                base = nil
                given = nil
                generation += 1
            }
        }
        try rows.flush()
    }
}
