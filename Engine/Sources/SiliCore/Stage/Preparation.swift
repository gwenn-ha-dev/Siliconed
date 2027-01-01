import CoreAI
import Foundation
import Synchronization

/// **A piece of what a preparation does ahead of a run**, by fronts on its client's queue (`front`: a run comes before the
/// pieces left, after those in hand): a function specialized (`Functions.specialize`), a stage of bands' reading
/// taken (`BandStage.read`), or a format measured, a block's (`Block.Format.Measurement`) or a stage of bands' (`BandStage.Formats`), whose pieces
/// come after it.
/// With nothing of its kin read on a Mac, a stage of bands opens at its soberest candidate (`Stage.choose`) — on the mini, a stage of four candidates at 1024² 2.6 to 6.0 s a run against 0.5 to 0.9 at its
/// tallest; on the M1 Pro, +3.7 to +4.8 s —; once read, its next opening bounds the others
/// from that reading (`Stage.estimates`) and takes the first that holds.
public enum Preparation: Sendable {
    case specialization(Functions.Specialization)
    case reading(BandStage.Candidates)
    case format(Block.Format.Measurement)
    /// A stage of bands' format, and what the stage specializes in the one it gives.
    case bands(BandStage.Formats, then: @Sendable (Block.Format) throws -> [Preparation])

    /// The unit a specialization compiles for; a reading's or a measurement's, nil.
    public var unit: ComputeUnitKind? { if case .specialization(let s) = self { s.unit } else { nil } }

    /// What it prepares: a function's asset, a stage's name.
    public var name: String {
        switch self {
        case .specialization(let s): s.asset.lastPathComponent
        case .reading(let c): c.name
        case .format(let m): m.name
        case .bands(let f, _): "the format of \(f.name)"
        }
    }

    /// **Pieces in the order they run**: a format measured first — its block's pieces come after it, in the format it
    /// gives —, then the ANE's specializations, the longest to compile, then the rest; each kind's order kept.
    public static func ordered(_ pieces: [Preparation]) -> [Preparation] {
        func rank(_ p: Preparation) -> Int {
            switch p {
            case .format, .bands: 0
            default: p.unit == .neuralEngine ? 1 : 2
            }
        }
        return pieces.enumerated().sorted { (rank($0.element), $0.offset) < (rank($1.element), $1.offset) }.map(\.element)
    }

    /// **Done**: the function specialized, the stage read, or the format measured; what comes after it, to run next
    /// (the block's preparation in the format measured).
    public func run() async throws -> [Preparation] {
        switch self {
        case .specialization(let s): try await Functions.specialize(s)
        case .reading(let c): try await BandStage.read(c)
        case .format(let m): return try await m.run()
        case .bands(let f, let then): return try then(try await f.measured())
        }
        return []
    }

    // MARK: - Side by side

    /// **How many functions are specialized for the GPU at once.** Core AI's compiler holds one core a function: 60 of
    /// them one by one 1.46 s, 0.44 by 4, 0.28 by 8, the process at 13, 28 and 45 MiB (the M5 Pro). Four
    /// leave cores to what the user does meanwhile, and a run asked for waits for four at most.
    public static let abreast = 4

    /// Whether it runs beside others: a specialization alone. A format times the GPU and a reading weighs the process:
    /// each by itself.
    public var besideOthers: Bool { if case .specialization = self { true } else { false } }

    /// **How many of `pieces`, from the first, run as one front**: the specializations that lead them, or the one piece
    /// that runs by itself.
    public static func front(_ pieces: [Preparation]) -> Int {
        max(pieces.prefix(while: \.besideOthers).count, min(pieces.count, 1))
    }

    /// **A front run**: the ANE's pieces asked for together, each by a process of its own (`Functions.specializeApart`:
    /// as many as B leaves room for), the others `abreast` at a time beside them; `going` asked before each, `began` told
    /// as it starts, `ended` as it ends, with the seconds it took (nil, stopped) and what is to run after it. What each gave, by its place; a piece
    /// `going` stopped, before it began or in its process, is not in it.
    public static func run(front pieces: [Preparation], while going: @escaping @Sendable () -> Bool,
                           began: @escaping @Sendable (Preparation) -> Void = { _ in },
                           ended: @escaping @Sendable (Preparation, Double?, [Preparation]) -> Void = { _, _, _ in }) async -> [Int: Result<[Preparation], any Error>] {
        let budget = pieces.lazy.compactMap { if case .specialization(let s) = $0 { s.budget } else { nil } }.first ?? 0
        let executable = Functions.executable
        return await run(front: pieces, neural: Functions.apartWidth(room: budget - Memory.footprint()), while: going, began: began, ended: ended) { p in
            guard case .specialization(let s) = p else { return try await stoppable(while: going) { try await p.run() } }
            guard s.unit == .neuralEngine, let executable else { return try await p.run() }
            return try await Functions.specializeApart(s, executable, while: going) ? [] : nil
        }
    }

    /// **`work`, its task cancelled once `going` says no**; nil, stopped, whatever its end then was: a format measured or a
    /// stage read is seconds of calls one after the other, which look at their task between two (`Block.Format.cycleSeconds`,
    /// `BandStage.run`). Run to its end, one held a call that came meanwhile 37 s (the M1 Pro).
    static func stoppable<T: Sendable>(while going: @escaping @Sendable () -> Bool, _ work: @escaping @Sendable () async throws -> T) async throws -> T? {
        let task = Task { try await work() }
        let watch = Task {
            while !Task.isCancelled {
                if !going() { return task.cancel() }
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        defer { watch.cancel() }
        do { return try await task.value } catch {
            guard going() else { return nil }
            throw error
        }
    }

    /// The front, `neural` of the ANE's at a time, `work` what a piece does; nil, stopped.
    static func run(front pieces: [Preparation], neural: Int, while going: @escaping @Sendable () -> Bool,
                    began: @escaping @Sendable (Preparation) -> Void,
                    ended: @escaping @Sendable (Preparation, Double?, [Preparation]) -> Void = { _, _, _ in },
                    _ work: @escaping @Sendable (Preparation) async throws -> [Preparation]?) async -> [Int: Result<[Preparation], any Error>] {
        let ane = pieces.indices.filter { pieces[$0].unit == .neuralEngine }, others = pieces.indices.filter { pieces[$0].unit != .neuralEngine }
        let given = Mutex<[Int: Result<[Preparation], any Error>]>([:])
        await withTaskGroup(of: Void.self) { group in
            for (places, width) in [(ane, neural), (others, abreast)] {
                let next = Shared(places)
                for _ in 0..<min(width, places.count) {
                    group.addTask {
                        while going(), let i = next.take() {
                            began(pieces[i])
                            let t = DispatchTime.now().uptimeNanoseconds
                            let gave: Result<[Preparation], any Error>
                            do {
                                guard let more = try await work(pieces[i]) else { return ended(pieces[i], nil, []) }
                                gave = .success(more)
                            } catch { gave = .failure(error) }
                            given.withLock { $0[i] = gave }
                            ended(pieces[i], Functions.seconds(since: t), (try? gave.get()) ?? [])
                        }
                    }
                }
            }
        }
        return given.withLock { $0 }
    }

    /// Places taken one by one, by whichever is free.
    private final class Shared: Sendable {
        private let left: Mutex<ArraySlice<Int>>
        init(_ places: [Int]) { left = Mutex(places[...]) }
        func take() -> Int? { left.withLock { $0.popFirst() } }
    }

    /// **Every piece run, front after front**, what a format measured gave put in its place (`ordered`), until `going`
    /// says no; `began` told each with how many there are in all so far, `ended` as a front tells it. A piece that fails is told and leaves the others
    /// to run. Whether every one ran, none failed.
    @discardableResult
    public static func run(_ pieces: [Preparation], while going: @escaping @Sendable () -> Bool = { true },
                           began: @escaping @Sendable (_ piece: Preparation, _ of: Int) -> Void = { _, _ in },
                           ended: @escaping @Sendable (Preparation, Double?, [Preparation]) -> Void = { _, _, _ in },
                           failed: (Preparation, any Error) -> Void) async -> Bool {
        var queue = pieces, of = pieces.count, clean = true
        while !queue.isEmpty, going() {
            let front = Array(queue.prefix(Self.front(queue))), all = of
            let gave = await run(front: front, while: going, began: { began($0, all) }, ended: ended)
            var more: [Preparation] = [], left: [Preparation] = []
            for (i, piece) in front.enumerated() {
                switch gave[i] {
                case .success(let given)?: more += given
                case .failure(let error)?:
                    failed(piece, error)
                    clean = false
                case nil: left.append(piece)
                }
            }
            of += more.count
            queue = ordered(more + left + queue.dropFirst(front.count))
        }
        return clean && queue.isEmpty
    }
}
