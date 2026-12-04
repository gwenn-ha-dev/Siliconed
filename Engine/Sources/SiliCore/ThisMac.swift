import CoreAI
import Foundation

/// **What this Mac measured, kept** (`this-mac.json`, beside `Functions.folder`): what no query gives and no paper
/// predicts, measured once here and read by every plan after. One record a key:
///
///     stages      by a stage's key (`Stage.key`): Core AI's share read under its functions, or the fuse's mark with its
///                 engine and the B it was taken under; the reserve; the extent its kin is bounded by (`StageMeasure`)
///     blocks      by a block's key: its ANE share in flight and the height of the calls it was judged at (`Flight`)
///     formats     by a block's form (`Block.Format.key`): the GPU's rate in f16 under the guard against its rate in the
///                 file's format (`Ratio`)
///     capacities  by arithmetic (the ANE reads codes or f16): the ANE's rate against the GPU's beside it, the GPU's alone
///                 against its own beside the ANE (`Capacity`); three at most, never let go
///
/// **One Mac, one system, one format**: Core AI's kernels and Metal's change with the OS, so the file holds what was
/// measured under one Mac's model and one system's build (`system`), in one format (`version`); a file of another is
/// no measure, and the first write replaces it (what an update left behind was never read again).
/// **Bounded** (`cap`): past it, what no plan read for the longest goes (`bounded`). Each key a plan consults is noted in
/// the process and dated at its next write (`read`), a write each stage's close (`Stage.keep`).
/// **A key carries the weights' identity**: a function's is its asset's name, which its client derives from what the
/// asset computes (its shapes); a block's ANE share, the block's key, likewise.
public struct ThisMac: Sendable, Equatable {
    /// The file's format; a file of another (or written before, with none) is no measure, replaced at the first write.
    public static let version = 2
    /// **The file's bound, encoded**: 512 KiB. It holds seven models in both variants at two sizes without letting a
    /// live key go — about 40 KB a model, variant and size: a form of bands 7.7 KB, a block's form 490 B, a stage with
    /// no extent 61 B (the M5 Pro's file re-encoded, 04/12/2026, where it had grown to 3.5 MB, 97 % of it extents).
    public static let cap = 512 << 10

    public private(set) var version = ThisMac.version
    /// The Mac and system it measured under (`ThisMac.system`).
    public private(set) var system = ThisMac.system
    /// What each stage's functions held, by the stage's key (`Stage.key`).
    public private(set) var stages: [String: StageMeasure] = [:]
    /// A block's ANE share in flight, by its key (`Block`).
    public private(set) var blocks: [String: Flight] = [:]
    /// The GPU's ratio by a block's form (`Block.Format.key`): no entry, never measured here.
    public private(set) var formats: [String: Ratio] = [:]
    /// **What this Mac's ANE does beside its GPU, by arithmetic** (`Block.arithmetic`).
    public var capacities: [String: Capacity] = [:]
    /// The stages whose extent is of each kin (`Stage.Extent.kin`): where a form's kin is found, none other looked at.
    /// Not in the file: built from `stages`.
    private var kins: [String: Set<String>] = [:]

    public init() {}

    /// **A stage's functions as this Mac read them** (`Stage.key`). `reading`: Core AI's share under them, its largest
    /// (the hint a height is chosen on, `Stage.estimates`); −1, the fuse stopped the process under them, a mark that
    /// holds for `engine`, the engine that took it, and under a B no larger than `under` (`reading(_:engine:budget:)`).
    /// `reserve`: what Core AI's share grew past the stage's first signal, at its largest (`Stage.signal`). `extent`: what
    /// the functions of its reading held, the same names at any shapes (`Stage.Extent`): a form never read is bounded
    /// from its kin's readings. `read`: the day a plan last read it (`day`); nil, none since it was written.
    public struct StageMeasure: Codable, Sendable, Equatable {
        public var reading: Int?
        public var engine: String?
        public var under: Int?
        public var reserve: Int?
        public var extent: Stage.Extent?
        public var read: Int?
        public init(reading: Int? = nil, engine: String? = nil, under: Int? = nil, reserve: Int? = nil, extent: Stage.Extent? = nil,
                    read: Int? = nil) {
            (self.reading, self.engine, self.under, self.reserve, self.extent, self.read) = (reading, engine, under, reserve, extent, read)
        }
    }

    /// **A block's share kept**: its ANE rows, where the next block of its key starts, and the tallest call of the cycles
    /// it was judged at (`Block.cut`; nil, a call a pass). A share judged at another height than the block opens at is
    /// a start, judged again there (`Block.rejudges`). (Kept without its height, the share of none was judged
    /// on calls of 1024 rows a block's first opening could not climb from, where the GPU alone lost 27 % to a call a pass
    /// and the share of 1024 rows 10 %, and every opening after ran at 1024 rows, 0.849 s a cycle against 0.782 at none:
    /// a transformer of 2 billion weights in bf16 beside the ANE, 4096 rows, on the M5 Pro, 03/12/2026.) `read`: as a
    /// stage's.
    public struct Flight: Codable, Sendable, Equatable {
        public var rows: Int
        public var cut: Int?
        public var read: Int?
        public init(rows: Int, cut: Int?) { (self.rows, self.cut) = (rows, cut) }
    }

    /// **The GPU's rate in f16 under the guard over its rate in the file's format**, of a block's form: what fixes a
    /// block's format while it is open (`Block.Format.chosen`). `read`: as a stage's.
    public struct Ratio: Codable, Sendable, Equatable {
        public var ratio: Double
        public var read: Int?
    }

    /// **An arithmetic's capacities on this Mac**: `ratio`, the ANE's rate against the GPU's beside it, FLOP for FLOP
    /// over a cycle's shared steps, smoothed from block to block — the share a block never run here starts at,
    /// S · ratio / (1 + ratio): each step's own ratio lies within ±10 % of the cycle's (24/11/2026 on the M5 Pro, two
    /// transformers of 6 and 13 billion weights, 0.29 to 0.39), less than a unit of the share apart. `alone`, κ: the GPU's
    /// rate alone against its rate beside the ANE, over the steps it shares — what predicts a block's cycle at 0 rows from
    /// its cycles at a share — T(0), the GPU's rows beside the ANE over every row and divided by κ, plus its own steps
    /// (`Block.zero`) —, measured where a block runs at 0, smoothed from block to block; not known yet, at its bound
    /// (`Block.aloneAtMost`), the share of none visited only where it could win with it. Kept by arithmetic rather than by
    /// block: 1.24 on the M5 Pro (21/11/2026), 1.00 on the M1 Pro (25/11, a transformer of 6 billion weights on its codes
    /// at 4096 rows: its GPU beside the ANE at 2048 rows, 13.01 s for every row, against 16.14 − 3.15 at 0), where the share
    /// of none measured on each key cost two cycles of eight at 16.8 and 16.1 s against 8.45 at the share.
    public struct Capacity: Codable, Sendable, Equatable {
        public var ratio: Double? = nil
        public var alone: Double? = nil
        public init(ratio: Double? = nil, alone: Double? = nil) { (self.ratio, self.alone) = (ratio, alone) }
    }

    /// What the file holds: these, its kin's index aside.
    private struct Stored: Codable {
        let version: Int, system: String
        let stages: [String: StageMeasure], blocks: [String: Flight], formats: [String: Ratio], capacities: [String: Capacity]
    }

    /// **The file's bytes read**: a file of another format (or of none) is no measure.
    public static func from(_ data: Data) throws -> ThisMac {
        let s = try JSONDecoder().decode(Stored.self, from: data)
        guard s.version == version else { throw Failure("this-mac.json: format \(s.version), not \(version)") }
        var m = ThisMac()
        (m.system, m.stages, m.blocks, m.formats, m.capacities) = (s.system, s.stages, s.blocks, s.formats, s.capacities)
        for (key, s) in m.stages { if let kin = s.extent?.kin { m.kins[kin, default: []].insert(key) } }
        return m
    }

    /// The key of a function's share: its unit and its asset's name.
    public static func shareKey(asset: String, unit: ComputeUnitKind) -> String { (unit == .neuralEngine ? "ane " : "gpu ") + asset }

    // MARK: - What a plan reads, noted

    /// **The reading under `key` as `engine` takes it under `budget`**: a −1 its own (`engine`), taken under a B no
    /// smaller (`under`); another engine's −1, or one taken under a smaller B than `budget`, nil, as never read, so
    /// that the functions are tried once more. No `budget`: the mark holds. `note`: a plan reads it (`noted`).
    public func reading(_ key: String, engine: String = ThisMac.engine, budget: Int? = nil, note: Bool = true) -> Int? {
        if note { Self.note(.stage, key) }
        guard let s = stages[key], let r = s.reading else { return nil }
        guard r == -1 else { return r }
        if s.engine != engine { return nil }
        if let budget, let under = s.under, budget > under { return nil }
        return r
    }

    /// What Core AI's share grew past the first signal of `key`'s functions (`Stage.signal`); nil, never read here.
    public func reserve(_ key: String, note: Bool = true) -> Int? {
        if note { Self.note(.stage, key) }
        return stages[key]?.reserve
    }

    /// The share kept for blocks of `key` (`Block`); nil, none.
    public func flight(_ key: String) -> Flight? {
        Self.note(.block, key)
        return blocks[key]
    }

    /// The GPU's ratio kept for a block's form (`Block.Format.key`); nil, never measured here.
    public func ratio(_ key: String) -> Double? {
        Self.note(.format, key)
        return formats[key]?.ratio
    }

    /// **The readings of `extent`'s kin** (`Stage.Extent.kin`, the same elements' names): each stage of that kin read
    /// here (a reading of no engine's mark), with its extent — the others never looked at. Not noted: a plan notes those it
    /// bounds from (`Stage.estimates`).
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
                              budget: Int? = nil) {
        var s = stages[key] ?? StageMeasure()
        let old = reading(key, engine: engine, budget: budget, note: false)
        if old != -1 { (s.reading, s.engine, s.under) = (max(old ?? 0, max(share, 0)), nil, nil) }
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

    /// A block's share kept, the day it was last read with it.
    public mutating func keep(flight: Flight, under key: String) {
        var f = flight
        f.read = blocks[key]?.read
        blocks[key] = f
    }

    /// A block's form's ratio kept.
    public mutating func keep(ratio: Double, under key: String) { formats[key] = Ratio(ratio: ratio, read: formats[key]?.read) }

    /// A stage's record put, its kin's index kept with it.
    private mutating func put(_ key: String, _ s: StageMeasure?) {
        if let kin = stages[key]?.extent?.kin {
            kins[kin]?.remove(key)
            if kins[kin]?.isEmpty == true { kins[kin] = nil }
        }
        stages[key] = s
        if let kin = s?.extent?.kin { kins[kin, default: []].insert(key) }
    }

    // MARK: - The bound

    /// What a record is, as `noted` and `bounded` name it.
    enum Kind: Int, Sendable { case stage, block, format }

    /// **The day of `date`**, as a record's `read` holds it: its year, month and day as one number (20261204), here.
    public static func day(_ date: Date = Date()) -> Int {
        let c = Calendar(identifier: .gregorian).dateComponents([.year, .month, .day], from: date)
        return c.year! * 10_000 + c.month! * 100 + c.day!
    }

    /// The keys read on `day`, each record of theirs that exists dated so (never back), and which of them were.
    mutating func date(_ read: [Noted: Int]) -> Set<Noted> {
        var dated = Set<Noted>()
        for (n, day) in read {
            switch n.kind {
            case .stage: if var s = stages[n.key] { s.read = max(s.read ?? day, day); stages[n.key] = s; dated.insert(n) }
            case .block: if blocks[n.key] != nil { blocks[n.key]!.read = max(blocks[n.key]!.read ?? day, day); dated.insert(n) }
            case .format: if formats[n.key] != nil { formats[n.key]!.read = max(formats[n.key]!.read ?? day, day); dated.insert(n) }
            }
        }
        return dated
    }

    /// **Encoded within `cap`**: past it, records go until it holds — first the fuse's marks of another engine than
    /// `engine` (no plan of this one takes them), then those no plan read since they were written, then the least recently
    /// read; never `engine`'s own marks, nor the capacities. What goes only makes a plan more prudent or measures again:
    /// a reading, an extent or a reserve gone, a form is bounded from a farther kin, or taken at its soberest under the
    /// fuse, and B holds; a share or a ratio gone is measured once more. The encoding.
    public mutating func bounded(cap: Int = ThisMac.cap, engine: String = ThisMac.engine) throws -> Data {
        var data = try Self.encoded(self)
        guard data.count > cap else { return data }
        var order: [(rank: Int, day: Int, kind: Kind, key: String)] = []
        for (key, s) in stages {
            if s.reading == -1 { if s.engine != engine { order.append((0, 0, .stage, key)) }; continue }
            order.append((s.read == nil ? 1 : 2, s.read ?? 0, .stage, key))
        }
        for (key, f) in blocks { order.append((f.read == nil ? 1 : 2, f.read ?? 0, .block, key)) }
        for (key, r) in formats { order.append((r.read == nil ? 1 : 2, r.read ?? 0, .format, key)) }
        order.sort { ($0.rank, $0.day, $0.kind.rawValue, $0.key) < ($1.rank, $1.day, $1.kind.rawValue, $1.key) }
        var next = order.makeIterator()
        while data.count > cap {
            // The records whose encodings cover what passes, gone; then encoded again (a record's size is its own, nearly).
            var freed = 0
            while freed < data.count - cap, let o = next.next() {
                switch o.kind {
                case .stage: freed += try Self.encoded(stages[o.key]).count + o.key.utf8.count + 4; put(o.key, nil)
                case .block: freed += try Self.encoded(blocks[o.key]).count + o.key.utf8.count + 4; blocks[o.key] = nil
                case .format: freed += try Self.encoded(formats[o.key]).count + o.key.utf8.count + 4; formats[o.key] = nil
                }
            }
            guard freed > 0 else { break }
            data = try Self.encoded(self)
        }
        return data
    }

    /// **The file's bytes**: compact (no indentation), its keys sorted — `jq` reads it.
    static func encoded(_ m: ThisMac) throws -> Data {
        try encoded(Stored(version: m.version, system: m.system, stages: m.stages, blocks: m.blocks, formats: m.formats, capacities: m.capacities))
    }

    static func encoded<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(value)
    }

    // MARK: - This engine, this system

    /// **This engine, as a mark of the fuse names it**: the UUID of the binary its code runs in (`LC_UUID`, read from the
    /// Mach-O header of its own code in memory). Every build is a binary of its own: an engine changed is a UUID changed,
    /// whatever the version its client gives itself (two builds of one number differ, 20/11). `""` where it has none.
    /// A mark holds for the engine that took it alone: a new one tries the functions once more, on every Mac — what
    /// stopped the fuse may have been the engine's own fault, since corrected (decided 21/11/2026, after a mark of the
    /// M1 Pro left a block's functions 2 % slower for good). Under a larger B than it was taken under, a mark is no
    /// reading either, the one thing kept that depends on B (decided 22/11/2026).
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

    // MARK: - The store

    /// Where it is kept: the client's to choose; nil, `this-mac.json` beside `Functions.folder`.
    nonisolated(unsafe) public static var file: URL? = nil
    public static var url: URL { file ?? Functions.folder.deletingLastPathComponent().appendingPathComponent("this-mac.json") }

    /// A key a plan read: what its record is dated by at the process's next write (`noted`).
    struct Noted: Hashable, Sendable { let kind: Kind, key: String }

    /// **The keys plans read in this process**, each with the day: a read writes nothing; at the next write, each
    /// record of them takes that day (`date`), at most a change a key and a day. Those with no record yet wait for one
    /// until the day ends: what is kept is one day's reads at most.
    nonisolated(unsafe) private static var noted: [Noted: Int] = [:]

    static func note(_ kind: Kind, _ key: String) {
        let day = day()
        lock.withLock { noted[Noted(kind: kind, key: key)] = day }
    }

    /// **What the process keeps at its next write** (`later`): applied over the file wherever it is read in the process
    /// (`current`), written with the next `update` — a stage's close, a fuse's mark, a ratio or a share judged.
    nonisolated(unsafe) private static var pending: [@Sendable (inout ThisMac) -> Void] = []

    /// **The file as last parsed or written, while it is the one on disk**: its path, inode, size and modification time
    /// the same, nothing else wrote it since. The flight reads it at every estimate: parsed each time, the 3 MB of an
    /// M5 Pro's file took 25 ms, the units idle at a cycle's start (30/11/2026); another process's write is a new file
    /// (`update` renames one beside), seen at the next read. `mac`: nil, no measure of this format and system.
    private struct Parsed { let path: String, inode: UInt64, size: Int64, modified: timespec, mac: ThisMac? }
    nonisolated(unsafe) private static var parsed: Parsed?
    /// `current` as last given, pending over the file, and the generation it was given at.
    nonisolated(unsafe) private static var given: (generation: Int, mac: ThisMac)?
    /// Bumped at each change of what `current` gives: a file parsed or written, a change pending or written.
    nonisolated(unsafe) private static var generation = 0
    private static let lock = NSLock()

    private static func stamp(_ path: String) -> (inode: UInt64, size: Int64, modified: timespec)? {
        var s = stat()
        guard stat(path, &s) == 0 else { return nil }
        return (UInt64(s.st_ino), Int64(s.st_size), s.st_mtimespec)
    }

    private static func same(_ d: Parsed, _ path: String, _ t: (inode: UInt64, size: Int64, modified: timespec)) -> Bool {
        d.path == path && d.inode == t.inode && d.size == t.size
            && d.modified.tv_sec == t.modified.tv_sec && d.modified.tv_nsec == t.modified.tv_nsec
    }

    /// Under `lock`: what the file holds for this system, nil where it holds none (no file, another format or system).
    private static func onDisk() -> ThisMac? {
        let path = url.path
        guard let before = stamp(path) else { return nil }
        if let d = parsed, same(d, path, before) { return d.mac }
        let read = (try? from(Data(contentsOf: url))).flatMap { $0.system == system ? $0 : nil }
        // Kept only where the file did not change while it was read.
        if let after = stamp(path), after.inode == before.inode, after.size == before.size,
           after.modified.tv_sec == before.modified.tv_sec, after.modified.tv_nsec == before.modified.tv_nsec {
            parsed = Parsed(path: path, inode: after.inode, size: after.size, modified: after.modified, mac: read)
            generation += 1
        }
        return read
    }

    /// **What this Mac measured under this system**, what the process will keep at its next write over it (`later`).
    public static var current: ThisMac {
        let (base, waiting, at, given) = lock.withLock { (onDisk() ?? ThisMac(), pending, generation, given) }
        if waiting.isEmpty { return base }
        if let given, given.generation == at { return given.mac }
        // Applied outside the lock: a change may read what a plan reads (`note`).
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

    /// What waits for a write, written: the changes kept for later, the reads dated.
    public static func flush() {
        guard lock.withLock({ !pending.isEmpty || !noted.isEmpty }) else { return }
        try? update { _ in }
    }

    /// **`change` written at once**, over what this system kept, with what waited for this write — the changes kept
    /// for later (`later`), the reads dated (`noted`) —, within the bound (`bounded`), nothing written where nothing
    /// changed. The file read, changed and written back under an exclusive `flock` on `<file>.lock`, the write atomic (a
    /// file beside, renamed). Two processes measure on one Mac (a client's worker, a command line, a test): each writes
    /// what it read back with its own change, and without the lock one's measures were lost to the other's write (19/11:
    /// a client's shares gone). A lock of its own on each opening, so the threads of one process exclude each other the
    /// same way.
    public static func update(_ change: (inout ThisMac) -> Void) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let fd = open(url.path + ".lock", O_RDWR | O_CREAT, 0o644)
        guard fd >= 0 else { throw Failure("\(url.path).lock: cannot open") }
        defer { close(fd) }
        guard flock(fd, LOCK_EX) == 0 else { throw Failure("\(url.path).lock: cannot lock") }
        defer { flock(fd, LOCK_UN) }
        let (onFile, waiting, read) = lock.withLock { (onDisk(), pending, noted) }
        let before = onFile ?? ThisMac()
        var mine = before
        for c in waiting { c(&mine) }
        change(&mine)
        let dated = mine.date(read)
        let changed = mine != before
        if changed {
            let data = try mine.bounded()
            try data.write(to: url, options: .atomic)
        }
        let path = url.path, today = day()
        lock.withLock {
            // What came meanwhile waits for the next write.
            pending.removeFirst(waiting.count)
            for n in dated where noted[n] == read[n] { noted[n] = nil }
            noted = noted.filter { $0.value >= today }
            if changed {
                parsed = stamp(path).map { Parsed(path: path, inode: $0.inode, size: $0.size, modified: $0.modified, mac: mine) }
            }
            generation += 1
        }
    }
}
