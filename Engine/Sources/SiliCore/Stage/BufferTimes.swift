import Foundation
import Metal
import ObjectiveC
import Synchronization

/// **A command buffer the GPU did not compute** (out of memory, a page it cannot read, its watchdog): Core AI says it on
/// the standard error alone, its call returns, and what it was to write keeps the values of before (measured on the M1
/// Pro: 136 buffers failed, the picture wrong and said good). Heard by the streams' queues: the next call of a stream
/// opened before it throws it (`SerialStream.encode`), and a client asks before it hands over what it computed (`check`).
public struct GPUFault: Error, CustomStringConvertible {
    public let description: String

    /// The buffers failed in this process so far: what `check` counts from.
    public static var count: Int { BufferTimes.all.faults.count }

    /// **Throws where a buffer failed since `count`**, every buffer committed so far done and heard: Metal may say it after
    /// the stream's wait has returned.
    public static func check(since count: Int) async throws {
        await BufferTimes.all.finished()
        try thrown(since: count)
    }

    /// `body`'s result, thrown away where a buffer failed meanwhile.
    public static func checked<T>(_ body: () async throws -> T) async throws -> T {
        let before = count, value = try await body()
        try await check(since: before)
        return value
    }

    static func thrown(since count: Int) throws {
        let f = BufferTimes.all.faults
        guard f.count == count else { throw GPUFault(description: "the GPU did not compute \(f.count - count) command buffer(s): \(f.last)") }
    }
}

/// **When the GPU computed a call: the start and the end Metal gives each of its command buffers** (`GPUStartTime`,
/// `GPUEndTime`, on `DispatchTime`'s clock). Core AI encodes a call into command buffers of its own, one or several, and
/// hands none back, but it asks our queue for each: every stream's queue says each one it makes (`listen`), and Metal
/// calls back once it is done; a call's times are kept under the trace alone (`Stages.tracing`), a fault always (`GPUFault`). No wait added, nothing else of the queue changed.
final class BufferTimes: Sendable {
    struct Span: Sendable, Equatable { var start, end: UInt64 }
    /// A buffer not done, never kept alive here: Core AI makes some it never commits, each one of the 64 its queue may have
    /// at once until it goes. Kept until `finished`, they held a queue whose calls nothing read before the end (a block's
    /// format measured under the trace) to its 64: the next call waited for one for ever, the stream's lock taken.
    ///
    /// An object of its own, so that nothing reads the buffer as the list moves: a struct copied under the lock copies its
    /// weak reference, which holds the buffer for that instant, and one its maker let go meanwhile ended there, its handler
    /// taking the lock again (the process stopped, once in some 500 steps of a training).
    private final class Running: @unchecked Sendable {
        weak let buffer: MTLCommandBuffer?
        let id: ObjectIdentifier
        init(_ buffer: MTLCommandBuffer, id: ObjectIdentifier) { (self.buffer, self.id) = (buffer, id) }
    }
    private struct State: @unchecked Sendable {
        var faults = 0, fault = ""
        var running: [Running] = [], spans: [Span] = [], waiting: [CheckedContinuation<Void, Never>] = []
    }
    private let state = Mutex(State())

    init() { keepsSpans = true }
    private init(keepsSpans: Bool) { self.keepsSpans = keepsSpans }
    private let keepsSpans: Bool

    /// **Every buffer of every stream of the process**, for its fault alone (`GPUFault`).
    static let all = BufferTimes(keepsSpans: false)
    /// How many failed so far, and the last one's words.
    var faults: (count: Int, last: String) { state.withLock { ($0.faults, $0.fault) } }
    /// Of a call written by hand.
    init(_ spans: [Span]) { keepsSpans = true; state.withLock { $0.spans = spans } }

    /// The spans the GPU computed the call over, by their start, overlapping ones joined: two buffers of a call may run
    /// at once. `nil` while one is not done, or where none was made: the call's time is not known.
    var spans: [Span]? {
        state.withLock { $0.running.isEmpty && !$0.spans.isEmpty ? Self.joined($0.spans) : nil }
    }

    static func joined(_ spans: [Span]) -> [Span] {
        var out: [Span] = []
        for s in spans.sorted(by: { $0.start < $1.start }) {
            if let last = out.last, s.start <= last.end { out[out.count - 1].end = max(last.end, s.end) } else { out.append(s) }
        }
        return out
    }

    /// **Its times given, the stream already waited for**: the stream's wait may return before Metal has said a buffer
    /// done. A buffer never committed computed nothing and is not waited for. Those read here are let go once the lock is
    /// given back: a buffer's end, which Metal calls back as it goes, takes it again (`add`) — let go under it, the
    /// process stopped there.
    func finished() async {
        await withCheckedContinuation { c in
            let (done, read) = state.withLock { s in
                let read = s.running.map(\.buffer)
                s.running = zip(s.running, read).filter { $1.map { $0.status != .notEnqueued && $0.status != .enqueued } ?? false }.map(\.0)
                if s.running.isEmpty { return (true, read) }
                s.waiting.append(c)
                return (false, read)
            }
            withExtendedLifetime(read) {}
            if done { c.resume() }
        }
    }

    private func add(_ buffer: MTLCommandBuffer) {
        // A queue's way to make one may go through another of its ways: said once.
        let id = ObjectIdentifier(buffer)
        guard state.withLock({ s in
            if s.running.contains(where: { $0.id == id }) { return false }
            s.running.append(Running(buffer, id: id))
            return true
        }) else { return }
        buffer.addCompletedHandler { [self] b in
            let span = Span(start: UInt64(max(b.gpuStartTime, 0) * 1e9), end: UInt64(max(b.gpuEndTime, 0) * 1e9))
            let waiting = state.withLock { s in
                s.running.removeAll { $0.id == id }
                if b.status == .error {
                    s.faults += 1
                    s.fault = b.error.map { "\($0)" } ?? "no reason given"
                }
                if keepsSpans, span.end > span.start { s.spans.append(span) }
                guard s.running.isEmpty else { return [CheckedContinuation<Void, Never>]() }
                defer { s.waiting = [] }
                return s.waiting
            }
            for c in waiting { c.resume() }
        }
    }

    /// **The call a queue's next buffers belong to**: set by the stream while it encodes one (`SerialStream.encode`), none
    /// for a buffer of the engine's own (a gate, a barrier), which computes nothing.
    final class Listener: Sendable {
        private let call = Mutex<BufferTimes?>(nil)
        func during<T>(_ times: BufferTimes?, _ body: () throws -> T) rethrows -> T {
            call.withLock { $0 = times }
            defer { call.withLock { $0 = nil } }
            return try body()
        }
        fileprivate func made(_ buffer: MTLCommandBuffer) {
            BufferTimes.all.add(buffer)
            call.withLock { $0 }?.add(buffer)
        }
    }

    /// **`queue` says each command buffer it makes to the listener returned**: this one object made of a subclass of its own
    /// class, whose makers of buffers call Metal's then the listener. Not a queue of ours that forwards to it: a buffer
    /// knows the queue that made it, and what continues a buffer into the next one would ask Metal's, unheard.
    static func listen(_ queue: MTLCommandQueue) -> Listener {
        let listener = Listener()
        objc_setAssociatedObject(queue, listenerKey, listener, .OBJC_ASSOCIATION_RETAIN)
        object_setClass(queue, heard(object_getClass(queue)!))
        return listener
    }

    nonisolated(unsafe) private static let listenerKey = UnsafeRawPointer(UnsafeMutableRawPointer.allocate(byteCount: 1, alignment: 1))
    private struct Made: @unchecked Sendable { let heard: AnyClass }
    private static let classes = Mutex<[ObjectIdentifier: Made]>([:])

    /// The subclass of `base` that says its buffers, made once.
    private static func heard(_ base: AnyClass) -> AnyClass {
        return classes.withLock { made in
            if let m = made[ObjectIdentifier(base)] { return m }
            guard let c = objc_allocateClassPair(base, "SiliCoreHeard_\(NSStringFromClass(base))", 0) else { preconditionFailure("no subclass of \(base)") }
            func say(_ queue: AnyObject, _ buffer: AnyObject?) -> AnyObject? {
                if let b = buffer as? MTLCommandBuffer { (objc_getAssociatedObject(queue, listenerKey) as? Listener)?.made(b) }
                return buffer
            }
            for name in ["commandBuffer", "commandBufferWithUnretainedReferences"] {
                let selector = NSSelectorFromString(name)
                guard let method = class_getInstanceMethod(base, selector) else { continue }
                typealias Make = @convention(c) (AnyObject, Selector) -> Unmanaged<AnyObject>?
                let make = unsafeBitCast(method_getImplementation(method), to: Make.self)
                let block: @convention(block) (AnyObject) -> AnyObject? = { say($0, make($0, selector)?.takeUnretainedValue()) }
                class_addMethod(c, selector, imp_implementationWithBlock(block), method_getTypeEncoding(method))
            }
            let selector = NSSelectorFromString("commandBufferWithDescriptor:")
            if let method = class_getInstanceMethod(base, selector) {
                typealias Make = @convention(c) (AnyObject, Selector, AnyObject) -> Unmanaged<AnyObject>?
                let make = unsafeBitCast(method_getImplementation(method), to: Make.self)
                let block: @convention(block) (AnyObject, AnyObject) -> AnyObject? = { say($0, make($0, selector, $1)?.takeUnretainedValue()) }
                class_addMethod(c, selector, imp_implementationWithBlock(block), method_getTypeEncoding(method))
            }
            objc_registerClassPair(c)
            made[ObjectIdentifier(base)] = Made(heard: c)
            return Made(heard: c)
        }.heard
    }
}
