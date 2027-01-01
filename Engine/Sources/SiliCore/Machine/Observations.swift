import CryptoKit
import Foundation
import IOKit.ps
import SQLite3

/// **What this Mac observed, appended and bounded** (a SQLite file of the system's `libsqlite3`, in WAL mode). One row an
/// observation, never rewritten: what a calculation took or held (`observed`) beside what the engine had predicted for it
/// (`predicted`), under a `key` that is a fingerprint of what is computed (`key(of:)`, never a name) and a `context` a
/// measure holds for (`Context`: the system's build, the power source, the engine's build).
///
/// **Bounded by construction**: the `perKey` latest observations of each key and context, and past `byteLimit` the keys
/// observed least recently go whole (`prune`). The file replaces a JSON that grew to 3 MB, was rewritten whole at every
/// move and lost what a neighbouring process had measured.
/// **Nothing touches the disk during calls**: the file is read whole at `init` and again at each `flush`, `note` only
/// appends to memory, and `flush` (called between calls, e.g. at a stage's close) posts the pending rows in one
/// transaction taken with `BEGIN IMMEDIATE` and a busy wait, so two processes writing at once lose nothing, and reads
/// what the others posted.
public final class Observations: @unchecked Sendable {
    public static let perKey = 32
    public static let byteLimit = 64 << 20

    /// What a measure holds for: it is no measure under another.
    public struct Context: Hashable, Sendable {
        public var system: String
        public var power: String
        public var engine: String
        public init(system: String, power: String, engine: String) {
            self.system = system
            self.power = power
            self.engine = engine
        }
        /// This process: the system's model and build (`ThisMac.system`), the power source, the engine's build.
        public static var current: Context { Context(system: ThisMac.system, power: powerSource(), engine: ThisMac.engine) }
        var label: String { "\(system)|\(power)|\(engine)" }

        /// `ac` on the mains, `battery` on a battery, `none` where no source reports (a desktop).
        static func powerSource() -> String {
            guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
                  let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String? else { return "none" }
            if type == kIOPMACPowerKey { return "ac" }
            return type == kIOPMBatteryPowerKey ? "battery" : "none"
        }
    }

    public struct Record: Sendable, Equatable {
        public var key: String
        public var kind: String
        public var context: String
        public var observed: Double
        public var predicted: Double?
        /// What a number does not say (a kept record's structure, a block's cut); nil, nothing.
        public var detail: String?
        /// The order the file gave it (0: pending, not posted yet).
        public var order: Int64
    }

    private struct Group: Hashable { var key: String; var context: String }

    private let db: OpaquePointer
    private let lock = NSLock()
    private let byteLimit: Int
    private var kept: [Group: [Record]] = [:]
    private var pending: [Record] = []
    private var lastOrder: Int64 = 0

    /// The fingerprint of what is computed, from the parts that define it (a function's operations and shapes, a block's
    /// form…): the same parts give the same key in any model.
    public static func key(of parts: [String]) -> String {
        var hash = SHA256()
        for p in parts {
            hash.update(data: Data(p.utf8))
            hash.update(data: Data([0]))
        }
        return hash.finalize().prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    public init(at url: URL, byteLimit: Int = Observations.byteLimit) throws {
        self.byteLimit = byteLimit
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var handle: OpaquePointer?
        guard sqlite3_open_v2(url.path, &handle, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nil) == SQLITE_OK,
              let handle else {
            let message = handle.map { String(cString: sqlite3_errmsg($0)) } ?? "no handle"
            sqlite3_close(handle)
            throw Failure.sqlite(message)
        }
        db = handle
        sqlite3_busy_timeout(db, 10_000)
        // auto_vacuum only takes on a file's first table; incremental, so `prune` returns what it frees.
        try run("PRAGMA auto_vacuum = INCREMENTAL")
        try run("PRAGMA journal_mode = WAL")
        try run("PRAGMA synchronous = NORMAL")
        try run("""
            CREATE TABLE IF NOT EXISTS observation (
                ord INTEGER PRIMARY KEY AUTOINCREMENT, key VARCHAR NOT NULL, kind VARCHAR NOT NULL, context VARCHAR NOT NULL,
                observed REAL NOT NULL, predicted REAL, detail VARCHAR)
            """)
        try run("CREATE INDEX IF NOT EXISTS observation_key ON observation (key, context, ord)")
        try load()
    }

    deinit { sqlite3_close(db) }

    public enum Failure: Error, Equatable {
        case sqlite(String)
        /// The file is no database, or a damaged one: nothing will read it again.
        case damaged(String)
    }

    private static func failure(_ code: Int32, _ db: OpaquePointer) -> Failure {
        let said = String(cString: sqlite3_errmsg(db))
        return [SQLITE_NOTADB, SQLITE_CORRUPT].contains(code & 0xFF) ? .damaged(said) : .sqlite(said)
    }

    // MARK: - In memory

    /// Appends an observation to memory: no disk (`flush` posts it).
    public func note(_ key: String, kind: String, observed: Double, predicted: Double? = nil, detail: String? = nil,
                     context: Context = .current) {
        lock.lock()
        defer { lock.unlock() }
        pending.append(Record(key: key, kind: kind, context: context.label, observed: observed, predicted: predicted, detail: detail, order: 0))
    }

    /// The latest observations of a key under a context, oldest first, the pending ones last.
    public func recent(_ key: String, context: Context = .current) -> [Record] {
        lock.lock()
        defer { lock.unlock() }
        let label = context.label
        let all = (kept[Group(key: key, context: label)] ?? []) + pending.filter { $0.key == key && $0.context == label }
        return Array(all.suffix(Self.perKey))
    }

    /// **Every observation held under `system`**, any key and context, in the order they were posted (the pending last).
    public func records(system: String) -> [Record] {
        lock.lock()
        defer { lock.unlock() }
        let prefix = system + "|"
        let posted = kept.values.joined().filter { $0.context.hasPrefix(prefix) }.sorted { $0.order < $1.order }
        return posted + pending.filter { $0.context.hasPrefix(prefix) }
    }

    /// Every key held, under any context.
    public var keys: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return Set(kept.keys.map(\.key)).union(pending.map(\.key))
    }

    // MARK: - On disk

    /// Posts the pending observations in one transaction, bounds the file, and reads what other processes posted.
    public func flush() throws {
        lock.lock()
        defer { lock.unlock() }
        if !pending.isEmpty {
            try run("BEGIN IMMEDIATE")
            do {
                var statement: OpaquePointer?
                try check(sqlite3_prepare_v2(db, "INSERT INTO observation (key, kind, context, observed, predicted, detail) VALUES (?, ?, ?, ?, ?, ?)", -1, &statement, nil))
                defer { sqlite3_finalize(statement) }
                for r in pending {
                    sqlite3_reset(statement)
                    sqlite3_bind_text(statement, 1, r.key, -1, Observations.transient)
                    sqlite3_bind_text(statement, 2, r.kind, -1, Observations.transient)
                    sqlite3_bind_text(statement, 3, r.context, -1, Observations.transient)
                    sqlite3_bind_double(statement, 4, r.observed)
                    if let p = r.predicted { sqlite3_bind_double(statement, 5, p) } else { sqlite3_bind_null(statement, 5) }
                    if let d = r.detail { sqlite3_bind_text(statement, 6, d, -1, Observations.transient) } else { sqlite3_bind_null(statement, 6) }
                    let posted = sqlite3_step(statement)
                    guard posted == SQLITE_DONE else { throw Self.failure(posted, db) }
                }
                try prune(touched: Set(pending.map(\.key)))
                try run("COMMIT")
            } catch {
                sqlite3_exec(db, "ROLLBACK", nil, nil, nil)
                throw error
            }
            pending = []
        }
        try load()
    }

    /// The bound: each touched key keeps its `perKey` latest per context; past `byteLimit` the keys last observed longest
    /// ago go whole, down to nine tenths of it (so the next write does not prune again).
    private func prune(touched: Set<String>) throws {
        for key in touched {
            try run("""
                DELETE FROM observation WHERE ord IN (
                    SELECT ord FROM (SELECT ord, ROW_NUMBER() OVER (PARTITION BY context ORDER BY ord DESC) AS rank
                                     FROM observation WHERE key = '\(key.replacingOccurrences(of: "'", with: "''"))') WHERE rank > \(Self.perKey))
                """)
        }
        guard liveBytes() > byteLimit else { return }
        let target = byteLimit / 10 * 9
        while liveBytes() > target {
            // Each pass takes a hundredth of the keys, the oldest; a row's own order is its recency.
            try run("""
                DELETE FROM observation WHERE key IN (
                    SELECT key FROM observation GROUP BY key ORDER BY MAX(ord) ASC
                    LIMIT MAX(1, (SELECT COUNT(DISTINCT key) FROM observation) / 100))
                """)
            try run("PRAGMA incremental_vacuum")
            if scalar("SELECT COUNT(*) FROM observation") == 0 { break }
        }
    }

    /// The file's pages in use, past what the free list holds.
    private func liveBytes() -> Int {
        (scalar("PRAGMA page_count") - scalar("PRAGMA freelist_count")) * scalar("PRAGMA page_size")
    }

    /// Reads the rows posted since the last read (a pruned row is gone from memory too, by the same bound).
    private func load() throws {
        var statement: OpaquePointer?
        try check(sqlite3_prepare_v2(db, "SELECT ord, key, kind, context, observed, predicted, detail FROM observation WHERE ord > ? ORDER BY ord", -1, &statement, nil))
        defer { sqlite3_finalize(statement) }
        sqlite3_bind_int64(statement, 1, lastOrder)
        var step = sqlite3_step(statement)
        while step == SQLITE_ROW {
            defer { step = sqlite3_step(statement) }
            let r = Record(key: string(statement, 1), kind: string(statement, 2), context: string(statement, 3),
                           observed: sqlite3_column_double(statement, 4),
                           predicted: sqlite3_column_type(statement, 5) == SQLITE_NULL ? nil : sqlite3_column_double(statement, 5),
                           detail: sqlite3_column_type(statement, 6) == SQLITE_NULL ? nil : string(statement, 6),
                           order: sqlite3_column_int64(statement, 0))
            lastOrder = r.order
            kept[Group(key: r.key, context: r.context), default: []].append(r)
            if kept[Group(key: r.key, context: r.context)]!.count > Self.perKey { kept[Group(key: r.key, context: r.context)]!.removeFirst() }
        }
        guard step == SQLITE_DONE else { throw Self.failure(step, db) }
        // Keys another process pruned whole are no longer in the file.
        let live = Set(try column("SELECT DISTINCT key FROM observation"))
        kept = kept.filter { live.contains($0.key.key) }
    }

    // MARK: - SQLite

    private static let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    private func string(_ statement: OpaquePointer?, _ i: Int32) -> String { String(cString: sqlite3_column_text(statement, i)) }

    private func check(_ code: Int32) throws {
        guard code == SQLITE_OK else { throw Self.failure(code, db) }
    }

    private func run(_ sql: String) throws {
        try check(sqlite3_exec(db, sql, nil, nil, nil))
    }

    private func scalar(_ sql: String) -> Int {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK else { return 0 }
        defer { sqlite3_finalize(statement) }
        return sqlite3_step(statement) == SQLITE_ROW ? Int(sqlite3_column_int64(statement, 0)) : 0
    }

    private func column(_ sql: String) throws -> [String] {
        var statement: OpaquePointer?
        try check(sqlite3_prepare_v2(db, sql, -1, &statement, nil))
        defer { sqlite3_finalize(statement) }
        var out: [String] = []
        while sqlite3_step(statement) == SQLITE_ROW { out.append(string(statement, 0)) }
        return out
    }
}
